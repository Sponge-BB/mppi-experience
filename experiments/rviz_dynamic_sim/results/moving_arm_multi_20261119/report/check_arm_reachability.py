#!/usr/bin/python3
"""Replay two arm targets from the measured appearance state in the numerical plant."""
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import yaml

REPORT = Path(__file__).resolve().parent
TRIAL = REPORT.parent/'arm_head_on/mppi_arm'
ROOT = next(p for p in REPORT.parents if (p/'src/mm_remani/scripts/standby_simulator.py').is_file())
SCRIPTS = ROOT/'src/mm_remani/scripts'
sys.path[:0] = [str(SCRIPTS), str(SCRIPTS/'mppi')]

from active_arm_model import PiperArmModel
from dynamic_rviz_scene import arm_box_witness, box_gaps
from native_reference import reference_polynomial
from standby_simulator import Plant, STEP


def appearance_state(event, start_time):
    with (TRIAL/'state.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    times = [start_time+float(row['t']) for row in rows]

    def measured(name):
        return np.interp(event['t'], times, [float(row[name]) for row in rows])

    return np.r_[[measured(k) for k in ('x', 'y', 'yaw', 'v', 'w')],
                 event['placement']['appearance_q'], [measured('dq%d' % i) for i in range(1, 7)]]


def original_reference():
    with (TRIAL/'control_events.jsonl').open() as stream:
        msg = yaml.safe_load(next(e['data'] for e in map(json.loads, stream) if e['kind'] == 'native_trajectory'))
    pieces = [SimpleNamespace(**p) for p in msg['trajectory']]
    reference = reference_polynomial(SimpleNamespace(trajectory=pieces, singul=msg['singul']), step=STEP)
    assert np.max(np.abs(reference[:, 2])) < 1e-3 and np.all(np.diff(reference[:, 1]) >= -1e-6)
    return reference


def check(target_deg, model, params, initial, reference, actor):
    plant = Plant(model, params['base_limits'], params['arm_velocity'], params['arm_acceleration'], initial[5:11])
    plant.state = initial.copy()
    phase = np.interp(initial[0], reference[:, 1], reference[:, 0])
    targets = np.deg2rad(target_deg)
    states = [initial.copy()]
    max_acceleration = 0.
    for step in range(1, int(20./STEP)+1):
        speed = np.interp(phase+step*STEP, reference[:, 0], reference[:, 4], right=0.)
        accel = plant.step([speed, 0.], targets, STEP)
        max_acceleration = max(max_acceleration, float(np.abs(accel).max()))
        states.append(plant.state.copy())
    states = np.asarray(states)
    first_hit = None
    arm_gap = base_gap = config_gap = float('inf')
    time_of_min = None
    n_fixed = len(model.fixed_spheres)
    for begin in range(0, len(states), 100):
        block = states[begin:begin+100]
        bodies = model.body_spheres_batch(block[:, 5:11], block[:, :3])
        config_gap = min(config_gap, float(model.configuration_gaps_batch(block[:, 5:11]).min()))
        for i, spheres in enumerate(bodies):
            t = (begin+i)*STEP
            center = np.asarray(actor['center'])+t*np.asarray(actor['velocity'])
            gaps = box_gaps(spheres, dict(actor, center=center))
            base_gap = min(base_gap, float(gaps[:n_fixed].min()))
            arm = float(gaps[n_fixed:].min())
            if first_hit is None and arm < 0.:
                first_hit = t
            if arm < arm_gap:
                arm_gap, time_of_min = arm, t
    return dict(target_deg=target_deg, first_arm_contact_after_appearance_s=first_hit,
                min_arm_gap_m=arm_gap, time_of_min_arm_gap_s=time_of_min, min_base_gap_m=base_gap,
                min_configuration_gap_m=config_gap, max_abs_joint_speed_rad_s=float(np.abs(states[:, 11:]).max()),
                max_abs_joint_acceleration_rad_s2=max_acceleration,
                joints_within_position_limits=bool(((states[:, 5:11] >= model.lower) &
                                                     (states[:, 5:11] <= model.upper)).all()),
                final_base_xy_m=states[-1, :2].tolist())


def main():
    event = json.loads((TRIAL/'obstacle_appearance.json').read_text())
    start = json.loads((TRIAL/'result.json').read_text())['start_time_s']
    params_file = TRIAL/'parameters.yaml'
    prefix = '/dynamic_rviz_simulator/'
    params = {k[len(prefix):]: v for k, v in yaml.safe_load(params_file.read_text()).items() if k.startswith(prefix)}
    model = PiperArmModel.from_parameters(params_file)
    state = appearance_state(event, start)
    actor = event['actor']
    reference = original_reference()
    # Static witness uses the exact pose from the obstacle appearance event.
    static_state = state.copy()
    static_state[:3] = event['placement']['appearance_base_pose']
    out = dict(trial='arm_head_on/mppi_arm', integration_step_s=STEP, duration_s=20.,
        method='Numerical counterfactual from logged appearance. Apply the arm target immediately, use the '
               'first native polynomial speed on its straight path, and propagate the box at its logged velocity. '
               'A signed gap below zero means contact. Values after first contact are hypothetical penetration.',
        scope='Two predetermined targets. This does not exhaust all possible joint trajectories.',
        arm_speed_limits_rad_s=params['arm_velocity'], arm_acceleration_limits_rad_s2=params['arm_acceleration'],
        initial_state=state.tolist(), box_velocity_m_s=actor['velocity'],
        static_witness=arm_box_witness(model, static_state, actor))
    for name, q in [('immediate_retract', [0, 140, -60, 0, 15, 0]), ('immediate_side_swing', [95, 30, -60, 0, 54, 0])]:
        out[name] = check(q, model, params, state, reference, actor)
    (REPORT/'arm_reachability_check.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()

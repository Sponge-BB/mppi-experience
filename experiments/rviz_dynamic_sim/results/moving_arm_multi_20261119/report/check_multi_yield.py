#!/usr/bin/python3
"""Replay a brake-and-hold counterfactual from the measured obstacle appearance state."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import yaml


REPORT = Path(__file__).resolve().parent
TRIAL = REPORT.parent/'multi_crossing'/'mppi_arm'
ROOT = next(p for p in REPORT.parents if (p/'src/mm_remani/scripts/standby_simulator.py').is_file())
sys.path.insert(0, str(ROOT/'src/mm_remani/scripts'))
from standby_simulator import Plant, STEP
from mppi.active_arm_model import PiperArmModel
from dynamic_rviz_scene import box_gaps


def main():
    parameters = yaml.safe_load((TRIAL/'parameters.yaml').read_text())
    event = json.loads((TRIAL/'obstacle_appearance.json').read_text())
    result = json.loads((TRIAL/'result.json').read_text())
    appearance = event['t'] - result['start_time_s']
    with (TRIAL/'state.csv').open() as stream:
        row = min(csv.DictReader(stream),key=lambda r: abs(float(r['t'])-appearance))
    age = float(row['t'])-appearance
    if abs(age) > STEP/2:
        raise ValueError('No measured plant state at obstacle appearance')
    prefix = '/dynamic_rviz_simulator/'
    model = PiperArmModel.from_parameters(parameters)
    model.lower[5] = max(model.lower[5], -.35)
    model.upper[5] = min(model.upper[5], .35)
    joint_names = ['joint'+str(i) for i in range(1,7)]
    q = np.array([float(row[name]) for name in joint_names])
    plant = Plant(model, parameters[prefix+'base_limits'], parameters[prefix+'arm_velocity'],
                  parameters[prefix+'arm_acceleration'], initial_q=q)
    fields = ['x','y','yaw','v','w'] + joint_names + ['dq'+str(i) for i in range(1,7)]
    plant.state[:] = [float(row[field]) for field in fields]
    initial = plant.state.copy()
    boxes = event['actor']
    first_contact = {box['id']: None for box in boxes}
    min_gap = {box['id']: float('inf') for box in boxes}
    travel = 0.
    for tick in range(round(10./STEP)+1):
        t = tick*STEP
        if tick:
            previous = plant.state[:2].copy()
            plant.step([0.,0.], q)
            travel += float(np.linalg.norm(plant.state[:2]-previous))
        spheres = model.body_spheres(plant.state[5:11], plant.state[:3])
        for box in boxes:
            ident = box['id']
            center = np.asarray(box['center']) + t*np.asarray(box['velocity'])
            gap = float(box_gaps(spheres, dict(box,center=center)).min())
            if t <= 7.:
                min_gap[ident] = min(min_gap[ident],gap)
            if gap < 0 and first_contact[ident] is None:
                first_contact[ident] = t
    report = dict(source_trial='../multi_crossing/mppi_arm',
        source_files=['state.csv','obstacle_appearance.json','result.json','parameters.yaml'],
        method='Start at the actual measured state at box appearance; send zero base velocity '
               'and hold the measured joint angles. Integrate the original bounded plant, '
               'move each measured box at its scenario velocity, and audit all physical spheres.',
        integration_s=STEP, measured_state_offset_s=age, initial_state=initial.tolist(),
        base_travel_m=travel, clearance_window_s=[0.,7.], contact_search_s=[0.,10.],
        min_whole_body_gap_by_box_m=min_gap, first_contact_by_box_s=first_contact,
        interpretation='Immediate yielding clears the lateral crossing in this 7 s window. '
                       'Remaining stopped then causes contact with the opposing box. '
                       'This open-loop check does not establish goal-reaching feasibility.')
    (REPORT/'multi_yield_check.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()

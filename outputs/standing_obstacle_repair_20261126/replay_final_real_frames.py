"""Offline comparison of the same saved MPPI actions with old and new obstacle margins."""
from dataclasses import replace
from datetime import datetime
import hashlib
import importlib.util
import inspect
import resource
import json
from pathlib import Path
import struct
import sys

import numpy as np
import rosbag
import yaml

OUT = Path(__file__).resolve().parent
WS = OUT.parents[1]
RUN = WS/'experiments/online_remani_validation/results/real_test_20261126-194023'
PRE = WS/'rollback/20261126-232939-before-standing-obstacle/files/src/mm_remani/scripts/mppi/active_arm_mppi.py'
sys.path.insert(0, str(WS/'src/mm_remani/scripts/mppi'))
from active_arm_mppi import Snapshot, WholeBodyMPPI
sys.path.insert(0, str(WS/'src/mm_remani/scripts'))
from whole_body_mppi import checked_first_step

def hashes():
    paths = ['src/mm_remani/scripts/whole_body_mppi.py',
             'src/mm_remani/scripts/mppi/active_arm_mppi.py',
             'src/mm_remani/scripts/mppi/native_reference_adapter.py',
             'src/mm_remani/scripts/mppi/active_arm_model.py',
             'devel/lib/libmppi_position_servo.so',
             'src/mm_remani/launch/exp0_real_predict.launch']
    return {path: hashlib.sha256((WS/path).read_bytes()).hexdigest() for path in paths}

from active_arm_model import PiperArmModel


def wire(message):
    data = message[1]
    offset = 4
    for _ in range(struct.unpack_from('<I', data)[0]):
        offset += 12 + struct.unpack_from('<I', data, offset)[0]
    return np.frombuffer(data, '<f8', count=struct.unpack_from('<I', data, offset+4)[0],
                         offset=offset+8)


def main():
    runtime_hashes = hashes()
    pre_spec = importlib.util.spec_from_file_location('frozen_prior_kernel', str(PRE))
    prior = importlib.util.module_from_spec(pre_spec)
    sys.modules[pre_spec.name] = prior
    pre_spec.loader.exec_module(prior)
    params = yaml.safe_load((RUN/'meta/vehicle-feedback-params.yaml').read_text())
    cfg = params['whole_body_mppi']
    assert cfg['hold_obstacle_endpoint_in_preview']
    model = PiperArmModel.from_parameters(params['remani_planner_node'])
    model.lower[5], model.upper[5] = max(model.lower[5], -.35), min(model.upper[5], .35)
    def make_kernel(cls):
        return cls(model, cfg['base_limits'],
            (model.lower, model.upper, cfg['arm_velocity'], cfg['arm_acceleration']), cfg['postures'],
            horizon=cfg['horizon'], step=1./cfg['rate_hz'], random_samples=cfg['random_samples'])
    kernel, current = make_kernel(prior.WholeBodyMPPI), make_kernel(WholeBodyMPPI)
    reference_run = json.loads((RUN/'meta/analysis/fast_clearance_replay.json').read_text())
    selected = {r['seq'] for r in reference_run['rows']}
    decisions = {}
    for path in sorted(RUN.glob('core_*.bag')):
        with rosbag.Bag(str(path)) as bag:
            for _, message, stamp in bag.read_messages(['/mppi/status']):
                status = json.loads(message.data)
                d = status['candidate_diagnostics']
                if 'structured_labels' in d and 'snapshot_header' in d:
                    seq = int(d['snapshot_header'][2])
                    if seq in selected:
                        decisions[seq] = (stamp.to_sec(), d)
    assert set(decisions) == selected
    begin = min(t for t, _ in decisions.values()) - 4.
    end = max(t for t, _ in decisions.values()) + 1.
    snapshots = {}
    previous = None
    for path in sorted(RUN.glob('geometry_*.bag')):
        with rosbag.Bag(str(path)) as bag:
            if not bag.get_message_count() or bag.get_end_time() < begin or bag.get_start_time() > end:
                continue
            for _, message, stamp in bag.read_messages(['/mppi/collision_snapshot'], raw=True):
                if stamp.to_sec() > end:
                    break
                data = wire(message)
                if previous is None and not data[20]:
                    continue
                previous = Snapshot.decode(data, previous)
                seq = int(data[2])
                if seq in selected:
                    snapshots[seq] = previous
    assert set(snapshots) == selected
    rows = []
    modes = ['forward', 'slower', 'stationary', 'steer_right', 'steer_left', 'reverse']
    for seq in sorted(selected):
        stamp, d = decisions[seq]
        state, ref, arm = map(np.array, (d['measured_state'], d['native_base_samples'], d['native_arm_reference']))
        tracking = dict(identity=d['reference_revision'], gear=d['native_gear'], base_samples=ref,
                        resume_distance=d['native_base_resume_distance'], yaw_hold_speed=d['native_yaw_hold_speed'])
        controls, labels = kernel.proposals(state, ref[:, :4], arm, tracking=tracking)
        assert list(map(list, labels)) == d['structured_labels'][:len(labels)]
        current_controls, current_labels = current.proposals(state, ref[:, :4], arm, tracking=tracking)
        assert labels == current_labels and np.array_equal(controls, current_controls)
        field = snapshots[seq]
        assert np.array_equal(field.header, d['snapshot_header'])
        old = prior.Snapshot(field.header, field.distance, field.groups, True, field.track_ids)
        new = replace(field, hold_obstacle_endpoint_in_preview=True)
        row = dict(seq=seq, time=datetime.fromtimestamp(stamp).astimezone().isoformat(timespec='milliseconds'),
                   n=len(labels), tracks=[dict(id=int(k), speed=float(np.linalg.norm(vel)),
                   stationary_s=float(field.header[18] - field.stationary_since[k][0])
                       if k in field.stationary_since else None)
                   for k, (vel, _) in zip(field.track_ids, field.groups)])
        for name, engine, snapshot in [('before', kernel, old), ('after', current, new)]:
            _, valid, _, _ = engine.evaluate(state, controls, ref[:, :4], arm, snapshot, d['plan_time'], tracking=tracking)
            indices = np.flatnonzero(valid)
            row[name] = dict(valid=int(sum(valid)), indices=indices.tolist(), modes=sorted({modes[i % 6] for i in indices}),
                             external_minimum_by_candidate_m=engine.last_external_gaps.tolist())
            if name == 'after':
                prefix_ok = []
                failures = {}
                for i in indices:
                    try:
                        checked_first_step(current, state, current_controls[i, 0], field, d['plan_time'], forecast_timing={})
                        prefix_ok.append(int(i))
                    except ValueError as err:
                        failures[str(i)] = str(err)
                row[name]['held_and_braked_prefix_valid_indices'] = prefix_ok
                row[name]['held_and_braked_prefix_failures'] = failures
                row[name]['prefix_vw_each'] = [current_controls[i, 0, :2].tolist() for i in prefix_ok]
            if name == 'before':
                assert valid.tolist() == d['structured_valid'][:len(labels)]
                row['original_max_gap_difference_m'] = float(np.max(np.abs(
                    kernel.last_external_gaps - np.array(d['structured_external_gaps'][:len(labels)]))))
                assert row['original_max_gap_difference_m'] < .001
        rows.append(row)
        print(row['time'], row['tracks'], row['before']['valid'], row['after']['valid'], row['n'])
    assert runtime_hashes == hashes()
    result = dict(method='At each original decision the measured base, arm, timed trajectory, original 3-second candidate and stop tail are used. Deterministic ordinary structured candidate controls are identical before and after. The old score is checked against recorded valid flags and clearance; the current complete kernel scores identical controls. Accepted candidates are rechecked for 0.30s held action plus braking on strict captured map at original plan time (without a newer map, scheduling or motor actuation). This is a per-frame geometry/command-prefix replay, not closed-loop evidence.',
                  real_run=RUN.relative_to(WS).as_posix(), baseline=PRE.relative_to(WS).as_posix(),
                  baseline_sha256=hashlib.sha256(PRE.read_bytes()).hexdigest(), runtime_sha256=runtime_hashes,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024., rows=rows)
    sha=runtime_hashes['src/mm_remani/scripts/mppi/active_arm_mppi.py'][:12]
    destination = OUT/('final_real_frames_'+sha+'.json')
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(result, indent=2)+'\n')
    print(destination, result['peak_rss_mib'])



if __name__ == '__main__':
    main()

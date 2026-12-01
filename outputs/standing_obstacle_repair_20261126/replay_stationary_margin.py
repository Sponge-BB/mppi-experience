"""Offline comparison of the same saved MPPI actions with old and new obstacle margins."""
from dataclasses import replace
from datetime import datetime
import hashlib
import importlib.util
import inspect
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
from active_arm_mppi import Snapshot
from active_arm_model import PiperArmModel


def wire(message):
    data = message[1]
    offset = 4
    for _ in range(struct.unpack_from('<I', data)[0]):
        offset += 12 + struct.unpack_from('<I', data, offset)[0]
    return np.frombuffer(data, '<f8', count=struct.unpack_from('<I', data, offset+4)[0],
                         offset=offset+8)


def main():
    pre_spec = importlib.util.spec_from_file_location('frozen_prior_kernel', str(PRE))
    prior = importlib.util.module_from_spec(pre_spec)
    sys.modules[pre_spec.name] = prior
    pre_spec.loader.exec_module(prior)
    params = yaml.safe_load((RUN/'meta/vehicle-feedback-params.yaml').read_text())
    cfg = params['whole_body_mppi']
    assert cfg['hold_obstacle_endpoint_in_preview']
    model = PiperArmModel.from_parameters(params['remani_planner_node'])
    model.lower[5], model.upper[5] = max(model.lower[5], -.35), min(model.upper[5], .35)
    kernel = prior.WholeBodyMPPI(model, cfg['base_limits'],
            (model.lower, model.upper, cfg['arm_velocity'], cfg['arm_acceleration']), cfg['postures'],
            horizon=cfg['horizon'], step=1./cfg['rate_hz'], random_samples=cfg['random_samples'])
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
        field = snapshots[seq]
        assert np.array_equal(field.header, d['snapshot_header'])
        old = prior.Snapshot(field.header, field.distance, field.groups, True, field.track_ids)
        new = replace(field, hold_obstacle_endpoint_in_preview=True)
        row = dict(seq=seq, time=datetime.fromtimestamp(stamp).astimezone().isoformat(timespec='milliseconds'),
                   n=len(labels), tracks=[dict(id=int(k), speed=float(np.linalg.norm(vel)),
                   stationary_s=float(field.header[18] - field.stationary_since[k][0])
                       if k in field.stationary_since else None)
                   for k, (vel, _) in zip(field.track_ids, field.groups)])
        for name, snapshot in [('before', old), ('after', new)]:
            _, valid, _, _ = kernel.evaluate(state, controls, ref[:, :4], arm, snapshot, d['plan_time'], tracking=tracking)
            indices = np.flatnonzero(valid)
            row[name] = dict(valid=int(sum(valid)), indices=indices.tolist(), modes=sorted({modes[i % 6] for i in indices}),
                             external_minimum_by_candidate_m=kernel.last_external_gaps.tolist())
            if name == 'before':
                assert valid.tolist() == d['structured_valid'][:len(labels)]
                row['original_max_gap_difference_m'] = float(np.max(np.abs(
                    kernel.last_external_gaps - np.array(d['structured_external_gaps'][:len(labels)]))))
                assert row['original_max_gap_difference_m'] < .001
        rows.append(row)
        print(row['time'], row['tracks'], row['before']['valid'], row['after']['valid'], row['n'])
    result = dict(method='Original recorded measured state, references, deterministic structured proposals and braking. Only Snapshot.query changes. All successive decoded observation packets through each decision provide stationary history. The latest strict command delivery check was not replaced. These are candidate decisions, not robot motions.',
                  baseline=PRE.relative_to(WS).as_posix(), snapshot_source_sha256=hashlib.sha256(
                      inspect.getsource(Snapshot).encode()).hexdigest(), rows=rows)
    (OUT/'stationary_margin_replay.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()

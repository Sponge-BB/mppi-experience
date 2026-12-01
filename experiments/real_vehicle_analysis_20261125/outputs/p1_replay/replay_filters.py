"""Replay measured scans with the old and deployed filter, without a ROS master.

Run after sourcing devel/setup.bash, with /usr/bin/python3 and
OPENBLAS_NUM_THREADS=1. Each process streams one geometry bag at a time.
"""
from collections import Counter
from functools import lru_cache
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import rosbag
import rospy
import tf2_py
import yaml

HERE = Path(__file__).resolve().parent
WS = HERE.parents[3]
SCRIPT = Path('src/mm_remani/scripts/velodyne_transformer.py')
BASELINE = WS / 'rollback/20261125-104832-filter-front-self-return/files' / SCRIPT
sys.path.insert(0, str(WS / SCRIPT.parent / 'mppi'))
from active_arm_model import PiperArmModel

RAW = '/livox/lidar_no_ground'
FULL = '/velodyne_points'
SPARSE = '/velodyne_points_mapping'


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hex_digest(points):
    return hashlib.sha256(np.ascontiguousarray(points, dtype='<f4').tobytes()).hexdigest()


def source_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_feedback(core_paths):
    buffer = tf2_py.BufferCore(rospy.Duration(1200))
    joints = {}
    edges = {('camera_init', 'body'), ('odom', 'base_link')}
    for path in core_paths:
        with rosbag.Bag(str(path)) as bag:
            for topic, msg, _ in bag.read_messages(['/tf', '/tf_static', '/mm/joint_states']):
                if topic == '/mm/joint_states':
                    joints[msg.header.stamp.to_nsec()] = [
                        msg.position[msg.name.index('joint'+str(i))] for i in range(1, 7)]
                    continue
                for tr in msg.transforms:
                    if topic == '/tf_static':
                        buffer.set_transform_static(tr, 'recording')
                    elif (tr.header.frame_id, tr.child_frame_id) in edges:
                        buffer.set_transform(tr, 'recording')
    stamps = sorted(joints)
    angles = np.array([joints[stamp] for stamp in stamps])
    return buffer, np.array(stamps), angles


def at_scan(stamp, times, angles):
    index = np.searchsorted(times, stamp)
    if index < len(times) and times[index] == stamp:
        return angles[index]
    if 0 < index < len(times):
        before, after = times[index-1:index+1]
        if after-before > 50_000_000:
            return None
        weight = (stamp-before)/(after-before)
        return (1.-weight)*angles[index-1] + weight*angles[index]
    index = 0 if index == 0 else len(times)-1
    return angles[index] if abs(times[index]-stamp) <= 20_000_000 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', choices=['123127', '151031'])
    parser.add_argument('--new-source', type=Path, default=WS/SCRIPT)
    args = parser.parse_args()
    old = load_source('before_echo', BASELINE)
    new = load_source('after_echo', args.new_source)
    folder = WS / 'experiments/online_remani_validation/results' / ('real_test_20261125-'+args.session)
    params = yaml.safe_load((folder/'meta/start-params.yaml').read_text())
    planner = params['remani_planner_node']
    model = PiperArmModel.from_parameters(planner)
    padding = old.self_filter_padding(model.fixed_spheres, params['robot_self_filter'].get('fixed_padding_overrides', []))
    grid = planner['grid_map']
    dims = np.array([grid['map_size_'+a] for a in 'xyz'])
    origin = np.r_[-dims[:2]/2., grid['ground_height']]
    ranges = np.array([grid['local_update_range_'+a] for a in 'xyz'])
    core = sorted(folder.glob('core_*.bag'))
    with rosbag.Bag(str(core[0])) as bag:
        start = bag.get_start_time()
    buffer, times, angles = load_feedback(core)

    @lru_cache(maxsize=40)
    def pose(stamp):
        time = rospy.Time(stamp//1_000_000_000, stamp%1_000_000_000)
        try:
            return [old.rigid_transform(buffer.lookup_transform_core('world', child, time))
                    for child in ('livox_frame', 'base_link')]
        except tf2_py.TransformException:
            return None

    counts = {topic: Counter() for topic in [RAW, FULL, SPARSE]}
    checks = Counter()
    missing = {topic: [] for topic in counts}
    residual = {topic: [] for topic in (FULL, SPARSE)}
    # Store only per-frame hashes, never a time series of whole clouds.
    digest = {key: {} for key in ('old_raw', 'new_raw', 'full', 'new_full', 'old_sparse', 'sparse')}
    changed_counts = Counter()
    for path in sorted(folder.glob('geometry_*.bag')):
        with rosbag.Bag(str(path)) as bag:
            for topic, msg, receipt in bag.read_messages([RAW, FULL, SPARSE]):
                assert msg.header.frame_id == 'livox_frame'
                stamp = msg.header.stamp.to_nsec()
                points = old.cloud_xyz(msg).astype(float)
                stats = counts[topic]
                stats['frames'] += 1
                stats['points'] += len(points)
                if topic == FULL:
                    digest['full'][stamp] = hex_digest(points)
                if topic == SPARSE:
                    digest['sparse'][stamp] = hex_digest(points)
                transforms = pose(stamp)
                if transforms is None:
                    missing[topic].append(stamp)
                    # Make the body gate true for every optical candidate. Equal
                    # masks in this upper-bound test prove equality for any pose
                    # without substituting a guessed TF for the missing one.
                    center = np.broadcast_to([.20, 0., .10], points.shape)
                    envelope_before = old.front_mount_echo_indices(points, center, np.eye(3), np.zeros(3))
                    envelope_after = new.front_mount_echo_indices(points, center, np.eye(3), np.zeros(3))
                    assert np.array_equal(envelope_before, envelope_after)
                    stats['frames_equal_without_tf_by_optical_envelope'] += 1
                    continue
                (rotation, pos), (base_rot, base_pos) = transforms
                world = points @ rotation.T + pos
                base = (world-base_pos) @ base_rot
                # Independent whole-array body bounds, no reuse of either mask.
                inside = ((base[:, 0] >= .15) & (base[:, 0] <= .245) &
                          (abs(base[:, 1]) <= .065) & (base[:, 2] >= -.01) & (base[:, 2] <= .20))
                before = np.ones(len(points), dtype=bool)
                after = before.copy()
                before[old.front_mount_echo_indices(points, world, base_rot, base_pos)] = False
                after[new.front_mount_echo_indices(points, world, base_rot, base_pos)] = False
                new_cut = before & ~after
                assert not np.any(~before & after)
                assert np.array_equal(before[~inside], after[~inside])
                stats['frames_checked_outside_equal'] += 1
                stats['outside_box_points_checked'] += int((~inside).sum())
                stats['points_newly_masked'] += int(new_cut.sum())
                stats['frames_newly_masked'] += int(new_cut.any())
                if topic != RAW:
                    x,y,z = points.T
                    # Broad inspection window, wider in all three directions than either band.
                    window = (x>-.13)&(x<-.05)&(abs(y)<.055)&(z>.055)&(z<.13)
                    for idx in np.flatnonzero(window):
                        residual[topic].append(dict(scan_stamp_ns=stamp, rx_s=round(receipt.to_sec()-start,6),
                            lidar_xyz=points[idx].tolist(), base_xyz=base[idx].tolist(),
                            world_xyz=world[idx].tolist(), rejected_after=bool(not after[idx])))
                if topic == RAW:
                    q = at_scan(stamp, times, angles)
                    if q is None:
                        stats['frames_without_joint_bracket'] += 1
                        continue
                    car = [base_pos[0], base_pos[1], np.arctan2(base_rot[1,0],base_rot[0,0])]
                    spheres = model.body_spheres(q, car)
                    physical = old.outside_self_spheres(world,spheres,padding)
                    digest['old_raw'][stamp] = hex_digest(points[physical & before])
                    digest['new_raw'][stamp] = hex_digest(points[physical & after])
                    changed_counts[stamp] = int((physical & new_cut).sum())
                elif topic == FULL:
                    digest['new_full'][stamp] = hex_digest(points[after])
                    valid = np.all(np.abs(points)<ranges,axis=1) & (world[:,2]>=origin[2]+.15)
                    idx = old.mapping_voxel_indices(world,pos,grid['resolution'],origin,dims,grid['max_ray_length'],valid)
                    digest['old_sparse'][stamp] = hex_digest(points[idx])
                    # Native first endpoint per voxel: removing an interior representative may
                    # promote a different point. Compare outside points after sparsification too.
                    if after.all():
                        idx_after = idx
                    else:
                        idx_after = np.flatnonzero(after)[new.mapping_voxel_indices(
                            world[after], pos, grid['resolution'],origin,dims,grid['max_ray_length'],valid[after])]
                    assert np.array_equal(points[idx[~inside[idx]]],points[idx_after[~inside[idx_after]]])
                    checks['full_to_sparse_outside_ordered_exact_frames'] += 1
        print(path.name, flush=True)

    for label, reconstructed, measured in [('raw_to_published_full','old_raw','full'),
                                             ('new_raw_to_refiltered_published_full','new_raw','new_full'),
                                             ('full_to_published_sparse','old_sparse','sparse')]:
        ordered = sorted(digest[reconstructed].keys() & digest[measured].keys())
        mismatches = [k for k in ordered if digest[reconstructed][k] != digest[measured][k]]
        checks[label+'_common_frames'] = len(ordered)
        checks[label+'_exact_frames'] = len(ordered)-len(mismatches)
        checks[label+'_mismatch_stamps_first_12'] = mismatches[:12]
        assert not mismatches, (label, mismatches)
    changed = {k:v for k,v in changed_counts.items() if v}
    expected = ({1795590677905361652, 1795590681305410385, 1795590971105145693, 1795591008604963303}
                if args.session == '151031' else set())
    assert set(changed) == expected and all(v==1 for v in changed.values())
    for topic, records in residual.items():
        assert {r['scan_stamp_ns'] for r in records} == expected
        assert all(r['rejected_after'] for r in records)
    report = dict(session=folder.name, old_source_sha256=source_hash(BASELINE),
        new_source_sha256=source_hash(args.new_source), cloud_counts=counts,
        outside_only='Each TF-covered frame had identical ordered outside-box rows before/after; compared again after native endpoint sparsification of the published full cloud. At missing-TF stamps both optical masks agree even with the body gate forced true, proving equality for any actual pose.',
        replay='Scan-stamped ROS tf2 plus interpolated recorded /mm/joint_states, 67 production collision spheres. Scheduling/freshness and driver delivery are not simulated. Raw-only masks can still be compared if joints are unavailable.',
        verification=checks, missing_tf_stamps_ns=missing, raw_output_points_changed_by_stamp=changed,
        changed_frame_count=len(changed), broad_roi_retained_outputs=residual)
    (HERE/('filters_'+args.session+'.json')).write_text(json.dumps(report, indent=2)+'\n')
    print('raw changes',len(changed),'residuals', {k:len(v) for k,v in residual.items()},'checks',dict(checks))


if __name__ == '__main__':
    main()

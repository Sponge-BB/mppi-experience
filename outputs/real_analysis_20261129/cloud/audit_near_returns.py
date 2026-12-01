"""Cross-check obstacle proximity and ray intersections in the 29 November recording.

Run from the workspace root with ROS Noetic and the workspace environment loaded.
A ray-box intersection is a geometric candidate. The bag does not label which
individual ray the map used, or which physical object reflected it.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import rosbag

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RECORDING = ROOT/'experiments/online_remani_validation/results/real_test_20261129-115953'
sys.path[:0] = [str(ROOT/'experiments/real_vehicle_analysis_20261125/outputs/p1_replay'),
                str(ROOT/'src/mm_remani/scripts')]
from replay_filters import load_feedback
from velodyne_transformer import cloud_xyz, rigid_transform

fields = np.genfromtxt(OUT/'field_at_cells.csv', delimiter=',', names=True)
scans = np.genfromtxt(OUT/'cloud_per_scan.csv', delimiter=',', names=True)
values = fields['cell_1']
released = ((values[:-1] == 0) & np.isfinite(values[1:]) &
            (np.nan_to_num(values[1:]) > 0))
by_scan = {}
for index in np.flatnonzero(released) + 1:
    fusion = fields['fusion_time'][index]
    source = scans['source_time'][np.searchsorted(scans['source_time'], fusion, side='right') - 1]
    # ROS nanoseconds to double are rounded differently across the two source
    # readers. A 0.1 ms lookup key is well below the measured 100 ms scan period.
    key = round(float(source), 4)
    assert key not in by_scan
    by_scan[key] = index

tf_buffer, _, _ = load_feedback(sorted(RECORDING.glob('core_*.bag')))
cell = np.array([1.075, -.225, .175])
nearby, crossings = [], []
for path in sorted(RECORDING.glob('geometry_*.bag')):
    with rosbag.Bag(str(path)) as bag:
        for _, message, _ in bag.read_messages(['/velodyne_points']):
            stamp = message.header.stamp
            rotation, origin = rigid_transform(
                tf_buffer.lookup_transform_core('world', 'livox_frame', stamp))
            points = cloud_xyz(message)
            relative_world = points @ rotation.T
            distance = np.linalg.norm(points, axis=1)
            observed = relative_world[:, 2] + origin[2] >= .15
            near = observed & (distance <= .15)
            # Only compare independent returns outside the 20 cm region of
            # interest. Use a symmetric +/-60 degree horizontal sector.
            other = (observed & (distance > .2) & (points[:, 0] > 0) &
                     (np.abs(points[:, 1]) < np.sqrt(3.)*points[:, 0]))
            annulus = (distance >= .4) & (distance <= .46)
            t = stamp.to_sec()
            nearby.append([t, int(near.sum()), float(distance[other].min(initial=np.inf)),
                           int((other & annulus).sum())])
            index = by_scan.get(round(t, 4))
            if index is None:
                continue

            # Segment/axis-aligned box intersection from sensor to endpoint.
            enter = np.zeros(len(points))
            leave = np.ones(len(points))
            hit = observed.copy()
            for axis in range(3):
                lo = cell[axis] - .025 - origin[axis]
                hi = cell[axis] + .025 - origin[axis]
                component = relative_world[:, axis]
                directed = component != 0.
                hit &= directed | ((lo <= 0.) & (hi >= 0.))
                a = lo/component[directed]
                b = hi/component[directed]
                enter[directed] = np.maximum(enter[directed], np.minimum(a, b))
                leave[directed] = np.minimum(leave[directed], np.maximum(a, b))
            hit &= enter <= leave
            crossings.append([t, fields['fusion_time'][index], int(fields['observation_seq'][index]),
                              int(hit.sum()), int((annulus & hit).sum()),
                              float(distance[hit].min(initial=np.inf))])

def save(name, header, rows):
    with (OUT/name).open('w') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

save('nearby_external_returns.csv', ['cloud_stamp','within_15cm_above_map_floor',
     'closest_other_forward_m','other_40_to_46cm_count'], nearby)
save('release_rays.csv', ['cloud_stamp','fusion_stamp','observation_seq',
     'all_intersecting_rays','intersecting_40_to_46cm_rays','closest_intersecting_range_m'], crossings)

a, b = np.asarray(nearby), np.asarray(crossings)
inside = a[:, 1] > 0
def distribution(rows):
    return dict(scans=len(rows), median_other_m=float(np.median(rows[:, 2])),
                with_other_within_50cm=int((rows[:, 2] <= .50).sum()),
                with_other_at_40_to_46cm=int((rows[:, 3] > 0).sum()),
                with_closest_other_over_60cm=int((rows[:, 2] > .60).sum()))
summary = dict(near_return_present=distribution(a[inside]), near_return_absent=distribution(a[~inside]),
               source_release_count=len(by_scan), matched_clouds=len(crossings),
               releases_with_any_intersecting_ray=int((b[:, 3] > 0).sum()),
               releases_with_intersecting_40_to_46cm_ray=int((b[:, 4] > 0).sum()),
               median_closest_intersecting_ray_range_m=float(np.median(b[:, 5])),
               fusion_minus_cloud_s=[float((b[:, 1]-b[:, 0]).min()),float((b[:, 1]-b[:, 0]).max())])
(OUT/'proposal_proximity_audit.json').write_text(json.dumps(summary, indent=2)+'\n')
print(json.dumps(summary, indent=2))

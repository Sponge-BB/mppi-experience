"""Benchmark the old and new mount masks on recorded scans with their scan-time transforms."""
from pathlib import Path
from time import perf_counter_ns
import json
import sys

import numpy as np
import rosbag
import tf2_py

workspace = Path.cwd()
sys.path.insert(0, str(workspace/'experiments/real_vehicle_analysis_20261125/outputs/p1_replay'))
import replay_filters as replay

dataset = workspace/'experiments/online_remani_validation/results/real_test_20261128-130454'
old = replay.load_source('old_mount', workspace/'rollback/20261128-173347-before-realtime-detour/files'/replay.SCRIPT)
new = replay.load_source('current_mount', workspace/replay.SCRIPT)
transforms, _, _ = replay.load_feedback(sorted(dataset.glob('core_*.bag')))
samples = [[], []]
points = []
for bag_path in sorted(dataset.glob('geometry_*.bag')):
    with rosbag.Bag(str(bag_path)) as bag:
        for _, msg, _ in bag.read_messages([replay.RAW]):
            try:
                poses = [new.rigid_transform(transforms.lookup_transform_core('world', frame, msg.header.stamp))
                         for frame in ('livox_frame','base_link')]
            except tf2_py.TransformException:
                continue
            xyz = new.cloud_xyz(msg).astype(float)
            world = xyz @ poses[0][0].T + poses[0][1]
            methods = [old.front_mount_echo_indices, new.front_mount_echo_indices]
            for index in ((0, 1) if len(points)%2 else (1, 0)):
                began = perf_counter_ns()
                for repeat in range(12):
                    methods[index](xyz, world, *poses[1])
                samples[index].append((perf_counter_ns()-began)/12000.)
            points.append(len(xyz))
            if len(points) >= 300:
                break
    if len(points) >= 300:
        break
result = dict(frames=len(points),median_points=int(np.median(points)),unit='microseconds per mount mask only',
              old_p50_p95=np.percentile(samples[0], [50,95]).tolist(),new_p50_p95=np.percentile(samples[1], [50,95]).tolist())
print(json.dumps(result,indent=2))

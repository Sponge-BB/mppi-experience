#!/usr/bin/python3
"""Export visualization-only ROS bags from the six closed-loop trial CSVs."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import rosbag
import rospy
import yaml
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Path as MeasuredPath
from sensor_msgs.msg import JointState
from std_msgs.msg import Header
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker, MarkerArray


HERE = Path(__file__).resolve().parent
GROUPS = ('native', 'mppi_arm', 'mppi_frozen')
JOINTS = ['joint%d' % i for i in range(1, 7)]
VISUAL_JOINTS = ['fr_wheel_joint', 'fl_wheel_joint', 'br_wheel_joint', 'bl_wheel_joint', 'joint7', 'joint8']
COLORS = [(.95, .28, .05), (.20, .72, .43), (.55, .32, .94)]


def export(directory):
    obstacles = defaultdict(list)
    with (directory/'obstacles.csv').open() as stream:
        for box in csv.DictReader(stream):
            obstacles[round(float(box['t']), 6)].append(box)
    result = json.loads((directory/'result.json').read_text())
    cutoff = result['elapsed_s']
    if result['first_violation']:
        # The simulator freezes both plant and obstacle after contact.
        cutoff = min(cutoff, result['first_violation']['t'] + 1.)
    base_z = yaml.safe_load((directory/'parameters.yaml').read_text()).get('/dynamic_rviz_simulator/base_z', .115)
    target = directory/'replay.bag'
    temp = target.with_suffix('.bag.tmp')
    path = MeasuredPath()
    last_ids = set()
    with rosbag.Bag(str(temp), 'w', compression='bz2') as bag, (directory/'state.csv').open() as states:
        for index, row in enumerate(csv.DictReader(states)):
            elapsed = float(row['t'])
            if elapsed > cutoff:
                break
            stamp = rospy.Time.from_sec(1. + elapsed)
            header = Header(stamp=stamp, frame_id='world')
            x, y, yaw = [float(row[key]) for key in ('x', 'y', 'yaw')]
            tf = TransformStamped(header=header, child_frame_id='base_link')
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = x, y, base_z
            tf.transform.rotation.z, tf.transform.rotation.w = math.sin(yaw/2), math.cos(yaw/2)
            bag.write('/tf', TFMessage(transforms=[tf]), stamp)
            positions = [float(row[k]) for k in JOINTS]
            joints = JointState(header=Header(stamp=stamp, frame_id='base_link'),
                name=JOINTS + VISUAL_JOINTS, position=positions + [0.]*6)
            bag.write('/sim/urdf_joint_states', joints, stamp)
            boxes = obstacles.get(round(elapsed, 6), [])
            current_ids = {int(box['id']) for box in boxes}
            markers = []
            if not index:
                markers.append(Marker(header=header, action=Marker.DELETEALL))
            for ident in sorted(last_ids-current_ids):
                markers.append(Marker(header=header, ns='boxes', id=ident, action=Marker.DELETE))
            for box in boxes:
                ident = int(box['id'])
                m = Marker(header=header, ns='boxes', id=ident, type=Marker.CUBE, action=Marker.ADD)
                m.pose.orientation.w = 1.
                m.pose.position.x, m.pose.position.y, m.pose.position.z = [float(box[k]) for k in ('x', 'y', 'z')]
                m.scale.x, m.scale.y, m.scale.z = [float(box['size_'+k]) for k in 'xyz']
                m.color.r, m.color.g, m.color.b = COLORS[ident-1]
                m.color.a = .8
                markers.append(m)
            bag.write('/sim/obstacle_markers', MarkerArray(markers=markers), stamp)
            last_ids = current_ids
            if index % 4 == 0:
                pose = PoseStamped(header=header)
                pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = x, y, .025
                pose.pose.orientation.w = 1.
                path.poses.append(pose)
                path.header = header
                bag.write('/sim/measured_path', path, stamp)
    with rosbag.Bag(str(temp)) as bag:
        topics = {k: v.message_count for k, v in bag.get_type_and_topic_info().topics.items()}
        assert set(topics) == {'/tf', '/sim/urdf_joint_states', '/sim/measured_path', '/sim/obstacle_markers'}
        assert topics['/tf'] == topics['/sim/urdf_joint_states'] == topics['/sim/obstacle_markers'] > 0
        duration = bag.get_end_time()-bag.get_start_time()
        observed = set()
        for _, frame, _ in bag.read_messages(topics=['/sim/obstacle_markers']):
            observed.update(m.id for m in frame.markers if m.action == Marker.ADD)
        assert observed == ({1} if directory.parent.name == 'arm_head_on' else {1, 2, 3})
    temp.replace(target)
    return dict(topics=topics, obstacle_ids=sorted(observed), seconds=duration, bytes=target.stat().st_size)


if __name__ == '__main__':
    report = {}
    for scene in ('arm_head_on', 'multi_crossing'):
        for group in GROUPS:
            report[scene+'/'+group] = export(HERE/scene/group)
    (HERE/'replay_index.json').write_text(json.dumps(report, indent=2)+'\n')

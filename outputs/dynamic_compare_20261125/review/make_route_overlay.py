#!/usr/bin/python3
"""Make read-only RViz markers from published REMANI polynomials and controller feedback."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import rosbag
import rospy
import yaml
from genpy.message import fill_message_args
from geometry_msgs.msg import Point
from quadrotor_msgs.msg import PolynomialTraj
from visualization_msgs.msg import Marker, MarkerArray

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src/mm_remani/scripts'))
from mppi.native_reference import NativeReference

TOPIC = '/review/remani_routes'
COLORS = {'first': (.42, .44, .49, .75), 'published': (.96, .52, .07, .98),
          'executing': (.07, .29, .74, 1.)}
HEIGHT = {'first': .045, 'published': .07, 'executing': .095}


def line(name, geometry, stamp):
    m = Marker()
    m.header.frame_id = 'world'
    m.header.stamp = stamp
    m.ns = name
    m.id = 0
    m.pose.orientation.w = 1.
    m.type = Marker.LINE_STRIP
    if geometry is None:
        m.action = Marker.DELETE
        return m
    m.color.r, m.color.g, m.color.b, m.color.a = COLORS[name]
    m.scale.x = .040 if name == 'published' else .027
    m.points = [Point(float(x), float(y), HEIGHT[name]) for x, y in geometry]
    return m


def make(trial, output):
    reference = NativeReference()
    geometry = {}
    first = published = executing = active_report = None
    events = []
    with (trial / 'control_events.jsonl').open() as f:
        for row in f:
            e = json.loads(row)
            if e['kind'] in ('native_trajectory', 'controller_progress'):
                events.append(e)
    events.sort(key=lambda e: e['ros_time'])
    output.parent.mkdir(parents=True, exist_ok=True)
    audit = []
    last_frame = None
    with rosbag.Bag(str(output), 'w', compression='lz4') as bag:
        for event in events:
            now = event['ros_time']
            stamp = rospy.Time.from_sec(now)
            data = event['data']
            changed = False
            if event['kind'] == 'native_trajectory':
                msg = PolynomialTraj()
                fill_message_args(msg, [yaml.safe_load(data) if isinstance(data, str) else data])
                action = reference.feed(msg, now)
                if action in ('replace', 'append'):
                    published = msg.header.stamp.to_nsec()
                    geometry[published] = np.vstack(reference.refs)[:, :2]
                    if first is None:
                        first = published
                    if active_report == published:
                        executing = published
                elif action in ('cancel', 'invalid'):
                    executing = published = active_report = None
                    geometry = {first: geometry[first]} if first in geometry else {}
                changed = action != 'notice'
                audit.append({'received_s': now, 'event': action, 'id': msg.trajectory_id,
                              'route_ns': msg.header.stamp.to_nsec(), 'detail': reference.error})
            else:
                # The controller transmits this identifier as a float64 ROS time.
                seen = int(round(data[0] * 1.e9))
                match = next((key for key in (published, executing)
                              if key is not None and abs(key - seen) <= 1), None)
                if seen == 0 or match is not None:
                    active_report = match
                    if executing != match:
                        executing = match
                        changed = True
                        audit.append({'received_s': now, 'event': 'controller', 'route_ns': match})
            if published is None and first is None:
                continue
            if not changed and last_frame is not None and now-last_frame < 1.0:
                continue
            marker = MarkerArray()
            # Hide coincident submitted/first routes after acceptance; distinct routes stay visible.
            visible = {'first': first if first not in (published, executing) else None,
                       'published': published if published != executing else None,
                       'executing': executing}
            for name, key in visible.items():
                marker.markers.append(line(name, geometry.get(key), stamp))
            bag.write(TOPIC, marker, stamp)
            last_frame = now
    if first is None or not any(e['event']=='controller' and e['route_ns'] for e in audit):
        raise ValueError('Replay has no confirmed controller reference: '+str(trial))
    output.with_suffix('.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trial', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    make(args.trial, args.output)

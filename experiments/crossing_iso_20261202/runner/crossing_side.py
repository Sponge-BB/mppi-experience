#!/usr/bin/python3
"""Read only completed bags. Compare newly published routes and actual poses at the crossing."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import rosbag


def inspect(run, reference_polynomial):
    actor = np.genfromtxt(run/'obstacles.csv', delimiter=',', names=True)
    actor = actor[(actor['id'] == 1) & (abs(actor['vy']) > .05)]
    if not len(actor):
        return []
    state = np.genfromtxt(run/'state.csv', delimiter=',', names=True)
    crossing_x, sign = actor[0]['x'], np.sign(actor[0]['vy'])
    end = min(actor['t'][-1], state['t'][-1])
    result = json.loads((run/'result.json').read_text())
    origin = 1000 + result['start_time_s']
    rows = []
    with rosbag.Bag(str(run/'planning.bag')) as bag:
        for _,msg,stamp in bag.read_messages(topics=['/planning/trajectory']):
            t = stamp.to_sec() - origin
            if t < actor['t'][0] or t > end or msg.action != 1 or not msg.trajectory:
                continue
            curve = reference_polynomial(msg, step=.045)
            close = abs(curve[:,1]-crossing_x) < .18
            if not np.any(close):
                continue
            y = curve[close,2]
            y_lane = float(np.median(y))
            rows.append([run.name, 'planned', round(t,3), int(msg.trajectory_id),
                         round(crossing_x,3), int(sign), round(y_lane,3),
                         round(float(sign*y_lane),3)])
    passing = np.flatnonzero((state['x'][1:]>=crossing_x) & (state['x'][:-1]<crossing_x))
    if len(passing):
        j=passing[0]
        xy=state[j:j+2]
        y_lane=float(np.interp(crossing_x, xy['x'], xy['y']))
        t=float(np.interp(crossing_x, xy['x'], xy['t']))
        rows.append([run.name, 'measured', round(t,3), '', round(crossing_x,3), int(sign),
                     round(y_lane,3), round(float(sign*y_lane),3)])
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('runs',type=Path,nargs='+')
    args=parser.parse_args()
    sys.path.insert(0,str(args.workspace/'src/mm_remani/scripts/mppi'))
    from native_reference import reference_polynomial
    with args.output.open('w', newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['trial','source','time_s','segment_id','cart_x_m','cart_motion_sign_y',
                         'y_at_crossing_m','y_signed_toward_cart_motion_m'])
        for run in args.runs:
            if (run/'result.json').is_file():
                writer.writerows(inspect(run,reference_polynomial))

#!/usr/bin/python3
"""Align actual obstacle returns, motion points and first contact in one run."""
import argparse
import csv
import json
from pathlib import Path

import yaml


def inspect(run):
    r=json.loads((run/'result.json').read_text())
    p=yaml.safe_load((run/'parameters.yaml').read_text())
    ev=[json.loads(l) for l in (run/'control_events.jsonl').open()]
    start=r['start_time_s']
    goal=next(e['ros_time'] for e in ev if e['kind']=='auto_goal')-1000.
    appear=r['appearance_time_s']
    contact=r.get('first_violation')
    end=start+(contact['t'] if contact else r['elapsed_s'])
    returns=[(float(row['t']),int(row['actor_visible_points'])) for row in csv.DictReader((run/'sensor_visibility.csv').open())
             if appear<=float(row['t'])<=end and row['actor_present']=='True']
    visible=[t for t,n in returns if n]
    empty=[t for t,n in returns if not n]
    headers=[e for e in ev if e['kind']=='collision_snapshot_header' and appear<=e['ros_time']-1000.<=end]
    moving=[e for e in headers if e['data'][13]>0]
    return {'run':str(run), 'tracker_enter_mps':p['/dynamic_obstacle_tracker/dynamic_enter_speed'],
        'tracker_exit_mps':p['/dynamic_obstacle_tracker/dynamic_exit_speed'],
        'cached_state':r['reason'],'goal_reached':r['goal_reached'],
        'actor_appears_after_goal_s':appear-goal,'initial_visible_points':returns[0][1] if returns else None,
        'last_nonempty_actor_scan_after_goal_s':visible[-1]-goal if visible else None,
        'first_zero_actor_scan_after_goal_s':empty[0]-goal if empty else None,
        'logged_map_revisions':len(headers),'revisions_with_nonzero_moving_points':len(moving),
        'first_moving_points_after_goal_s':moving[0]['ros_time']-1000.-goal if moving else None,
        'collision_after_goal_s':end-goal if contact else None,
        'time_since_last_actor_return_at_collision_s':end-visible[-1] if contact and visible else None,
        'body_gaps_at_collision_m':contact.get('box_gaps_m') if contact else None,
        'measured_base_speed_at_collision_mps':contact['state'][3] if contact else None}

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',nargs='+',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); args.out.write_text(json.dumps([inspect(d) for d in args.runs],indent=2,ensure_ascii=False)+'\n')

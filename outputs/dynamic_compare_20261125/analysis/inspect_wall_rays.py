#!/usr/bin/python3
"""Test if any simulated background ray could clear the logged high arm position."""
import csv
import json
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
TRIAL = HERE.parents[1] / 'rviz_pure_crossing/run95'
res = json.loads((TRIAL/'result.json').read_text())
state = np.genfromtxt(TRIAL/'state.csv', delimiter=',', names=True)
with (TRIAL/'sensor_visibility.csv').open() as f:
    scans = list(csv.DictReader(f))
last_actor = max(float(s['stamp_ros_s']) for s in scans if s['actor_present']=='True')
with (TRIAL/'control_events.jsonl').open() as f:
    events = [json.loads(line) for line in f]
next_route = next(e['ros_time'] for e in events if e['kind']=='native_trajectory' and e['ros_time']>last_actor)
log = (TRIAL/'launch.log').read_text()
m = re.search(r'\[\w+\] \[[^,]+, ([\d.]+)\]: checkManiObsCollision ESDF failure: link=5, pt=\[(1\.779), (0\.068), (1\.096)\]', log)
stamp, *point = map(float, m.groups())
# Walls and surface sampling are copied from StandbySimulator.__init__.
wall = np.asarray([(x,y,z) for x in np.arange(-4.,4.001,.08) for y in (-3.,3.)
                   for z in np.arange(.1,1.61,.12)] +
                  [(x,y,z) for x in (-4.,4.) for y in np.arange(-3.,3.001,.08)
                   for z in np.arange(.1,1.61,.12)])
offset = res['base_to_lidar_xyz_m']
records = []
for scan in scans:
    t = float(scan['stamp_ros_s'])
    if not last_actor < t <= next_route:
        continue
    sample_time = float(scan['t']) - res['start_time_s']
    x,y,yaw = [np.interp(sample_time,state['t'],state[k]) for k in ('x','y','yaw')]
    origin = np.array([x+np.cos(yaw)*offset[0]-np.sin(yaw)*offset[1],
                       y+np.sin(yaw)*offset[0]+np.cos(yaw)*offset[1],res['lidar_ground_z_m']])
    d = wall-origin
    u = np.clip(((np.array(point)-origin)*d).sum(axis=1)/(d*d).sum(axis=1),0.,1.)
    closest = np.linalg.norm(origin + u[:,None]*d - point,axis=1).min()
    records.append({'scan_s':t,'nearest_possible_wall_ray_m':float(closest)})
out = {'trial':str(TRIAL),'logged_arm_test_point_m':point,'collision_query_stamp_s':stamp,
       'last_scan_with_actor_s':last_actor,'next_published_route_s':next_route,'evaluated_scans':len(records),
       'min_m':min(r['nearest_possible_wall_ray_m'] for r in records),
       'max_m':max(r['nearest_possible_wall_ray_m'] for r in records),
       'interpretation':'所有墙面采样点都当可见，不计视场或遮挡；到最近背景线段的下界。车辆姿态由20 Hz记录插值。测试点为ESDF检查的机械臂位置，不能据此得出某个单元格的占据概率。','scans':records}
(HERE/'historical_wall_rays.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(len(records),out['min_m'],out['max_m'])

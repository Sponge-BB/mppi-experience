"""Format the matched bag observations. Run extract.py and geometry.py first."""
import csv
import json
import pickle
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
db = pickle.load(open('/tmp/side29.pkl', 'rb'))
scans = pickle.load(open('/tmp/side29_scan.pkl', 'rb'))
goals = db['/move_base_simple/goal']
odom = np.array([pose for _, pose in db['/odom']])
ids = {2: 5078, 4: 6466}

def time_string(t):
    return datetime.fromtimestamp(t).strftime('%H:%M:%S.%f')[:-3]

def emit(file, rows):
    with (out/file).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

positions = []
decisions = []
summary = {}
for goal, ident in ids.items():
    start, stop = goals[goal-1][0], goals[goal][0]
    plans = [(t,a) for t,a in db['/planning/trajectory'] if start<=t<stop and a[4] is not None]
    first_stamp = plans[0][1][0]
    reference = np.concatenate([a[4] for t,a in plans if a[0]==first_stamp])[:,1:3]
    emit('goal%d_first_native_route.csv'%goal, [dict(x=x,y=y) for x,y in reference])
    arc_start=next(t for t,r in db['/mppi/status'] if start<=t<stop and
                   r.get('state')=='command_delivered' and r.get('selection')=='obstruction_arc')
    entry_plan=next(a for t,a in reversed(plans) if t<=arc_start)
    entry_route=np.concatenate([a[4] for t,a in plans if a[0]==entry_plan[0]])[:,1:3]
    emit('goal%d_native_route_at_detour.csv'%goal, [dict(x=x,y=y) for x,y in entry_route])

    for r in scans:
        if r['goal']!=goal:
            continue
        t=r['t']
        x,y,yaw,v,w=r['pose']
        p=r['tracked'].get(ident, {})
        row = dict(goal=goal,stamp=t,time=time_string(t),x=x,y=y,yaw=yaw,
                   odom_v=v,odom_w=w,
                   first_native_departure_m=np.linalg.norm(reference-[x,y],axis=1).min(),
                   detour_entry_native_departure_m=np.linalg.norm(entry_route-[x,y],axis=1).min(),
                   track_id=ident, tracked_points=p.get('n',0),
                   track_cx=(p.get('mean')or [None]*6)[0],
                   track_cy=(p.get('mean')or [None]*6)[1],
                   track_vx=(p.get('mean')or [None]*6)[3],
                   track_vy=(p.get('mean')or [None]*6)[4],
                   track_body_forward=(p.get('local_center')or[None,None])[0],
                   track_body_left=(p.get('local_center')or[None,None])[1],
                   other_patch_points=r['patch_size'])
        for name,val in [('track',p.get('gap')),('other_patch',r['patch']),('any_unassigned',r['untracked'])]:
            for key,v in zip(('gap','x','y','z'),val or [None]*4):
                row[name+'_'+key]=v
        positions.append(row)

    statuses = [(t,r) for t,r in db['/mppi/status'] if start<=t<stop and r.get('state')=='command_delivered']
    for t,r in statuses:
        sel = r.get('selection')
        if sel not in ('obstruction_arc','detour_rejoin','obstruction_yield','obstruction_retreat'):
            continue
        ob = r.get('base_obstruction_search') or {}
        pg = r.get('pass_guidance') or {}
        row = dict(goal=goal,stamp=t,time=time_string(t),selection=sel,side=r.get('selected_family'),
                   stage=pg.get('stage'),profile=ob.get('profile'),template=ob.get('arc_template'),
                   cmd_v=r.get('base_v'),cmd_w=r.get('base_w'),
                   sensed_id=ob.get('track_id',pg.get('track_id')))
        for j,side in enumerate(('left','right')):
            ix=range(1+j,7,2)
            gaps=ob.get('external_gaps_m') or []
            valid=ob.get('valid') or []
            validated=[gaps[k] for k in ix if len(gaps)>k and valid[k]]
            row[side+'_max_geom_valid_gap']=max(validated,default=None)
            req=ob.get('required_side_offset_m') or []
            row[side+'_required_offset_m']=req[j] if len(req)>j else None
        decisions.append(row)
    pose=odom[(odom[:,0]>=start)&(odom[:,0]<stop)]
    off=np.linalg.norm(pose[:,None,1:3]-reference,axis=2).min(axis=1)
    summary[goal] = dict(max_departure_from_first_native_route_m=off.max(),
                         max_departure_time=time_string(pose[off.argmax(),0]),
                         arc_counts=dict(Counter(r.get('selected_family') for t,r in statuses
                                                if r.get('selection')=='obstruction_arc')),
                         guided_counts=dict(Counter((r.get('pass_guidance')or{}).get('stage') for t,r in statuses
                                                   if r.get('selection')=='detour_rejoin')))
emit('measured_clearance.csv', positions)
emit('detour_decisions.csv', decisions)
windows = {2:['12:04:22.5','12:04:37.5','12:04:42.5','12:04:48.5'],
           4:['12:06:07.5','12:06:16.5','12:06:22.5']}
for goal, times in windows.items():
    summary[goal]['one_second_windows']={}
    for txt in times:
        t=datetime.strptime('2026-11-29 '+txt,'%Y-%m-%d %H:%M:%S.%f').timestamp()
        rr=[r for r in positions if r['goal']==goal and abs(r['stamp']-t)<.5]
        d=dict(scans=len(rr),patch_frames=sum(r['other_patch_points']>0 for r in rr))
        for k in ('other_patch_points','other_patch_gap','track_gap','track_cx','track_cy',
                  'track_body_left','any_unassigned_gap','x','y','yaw'):
            samples=[r[k] for r in rr if r[k] is not None]
            d[k]=round(np.median(samples),4) if samples else None
        summary[goal]['one_second_windows'][txt]=d
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))

"""Cross-check vehicle traces and the actual MPPI distance field for the crossing regression."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

workspace=Path('/home/h/remani_ws')
sys.path.insert(0,str(workspace/'src/mm_remani/scripts/mppi'))
from active_arm_mppi import Snapshot

def read_json(path):
    return json.loads(path.read_text())

def read_trace(path):
    return np.genfromtxt(path, delimiter=',', names=True)

def corridor(field, actor_x):
    sn=Snapshot.decode(field)
    h=sn.header
    centers=[h[8+i]+(np.arange(sn.distance.shape[i])+.5)*h[11] for i in range(3)]
    cx,cy,cz=centers
    selection=np.ix_(abs(cx-actor_x)<=.30, abs(cy)<=.25,(cz>=.20)&(cz<=1.60))
    distance=sn.distance[selection]
    assert distance.size and np.isfinite(distance).all()
    return dict(cells=int(distance.size), cells_with_distance_at_most_half_a_cell=int((distance<=.5*h[11]).sum()),
                minimum_field_distance_m=float(distance.min()))

def trial(root, name, parked):
    p=root/name
    r=read_json(p/'result.json'); assert r['completed'] and not r['error']
    state=read_trace(p/'state.csv'); obst=read_trace(p/'obstacles.csv')
    assert set(obst['id'])=={1.} and np.ptp(obst['x'])<1e-6
    assert np.allclose(obst['vx'],0) and np.isclose(obst['y'][0],-1.75)
    expected=obst['y'][0]+.42*(obst['t']-obst['t'][0])
    assert np.allclose(obst['y'],np.minimum(expected,0.) if parked else expected)
    if parked:
        assert abs(obst['t'][-1]-state['t'][-1])<.15 and np.allclose(obst['vy'][obst['y']==0],0)
    else:
        assert 3.15<obst['y'][-1]<3.2 and np.allclose(obst['vy'],.42)
    with (p/'control_events.jsonl').open() as f:
        reaches=[e['data']['sim_time_s']-r['start_time_s'] for row in f if (e:=json.loads(row))['kind']=='scene' and e['data'].get('goal_reached')]
    results=dict(goal_reached=r['goal_reached'], collision_physical=r['collision_physical'],
        first_goal_elapsed_s=min(reaches,default=None), actual_path_m=r['base_path_length_m'],
        max_abs_lateral_m=float(abs(state['y']).max()),minimum_base_actor_gap_m=r['min_base_box_gap_m'],
        minimum_arm_actor_gap_m=r['min_arm_box_gap_m'], actor_appears_s=float(obst['t'][0]),
        actor_reaches_centerline_s=float(obst['t'][0]+1.75/.42), actor_last_observed_s=float(obst['t'][-1]))
    if (p/'crossing_field_capture.json').is_file():
        results['corridor']=[]
        for f in read_json(p/'crossing_field_capture.json')['records']:
            with np.load(p/f['file']) as payload: checks=corridor(payload['wire'],obst['x'][0])
            results['corridor'].append(dict(seconds_since_actor_appeared=f['elapsed_since_actor_appearance_s'],
                dynamic_points=f['dynamic_points'],**checks))
    if not parked:
        results['max_abs_lateral_after_actor_left_m']=float(np.max(abs(state['y'][state['t']>obst['t'][-1]])))
    if (p/'deployed_mapping.json').exists():results['runtime']=read_json(p/'deployed_mapping.json')
    return results

if __name__=='__main__':
    out=workspace/'outputs/crossing_recovery_20261126'
    data={n:trial(out,n,n=='stopped_in_lane') for n in ['baseline','final_crossing_A','final_crossing_B','stopped_in_lane']}
    data['scope']='Real REMANI, tracker and MPPI with a simulated delayed whole-body robot. Crossing A/B used an unchanged crossing fixture and the verified final production library. The stopped control used the same setup with y clamped at zero. Time is measured from trial start. Corridor spans |x−crossing_x| ≤ 0.30 m, |y| ≤ 0.25 m and z in [0.20,1.60] m. Corridor counts describe ESDF samples and are independent of direct simulated collision checks.'
    (out/'comparison.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')

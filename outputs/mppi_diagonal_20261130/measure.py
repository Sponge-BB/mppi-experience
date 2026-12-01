"""Measure delivered detour commands on the simulated plant clock."""
import json
from pathlib import Path
import sys
from collections import Counter

import numpy as np

ws = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ws/'src/mm_remani/scripts/mppi'))
from active_arm_model import PiperArmModel

root = Path(__file__).resolve().parent
def measure(p):
    plant = np.genfromtxt(p/'state.csv', delimiter=',', names=True)
    obs = np.genfromtxt(p/'obstacles.csv', delimiter=',', names=True)
    result = json.loads((p/'result.json').read_text())
    events = []
    profiles = Counter()
    for line in (p/'control_events.jsonl').open():
        e = json.loads(line)
        d = e['data']
        if e['kind'] != 'mppi_full' or d.get('state') != 'command_delivered':
            continue
        s = d.get('base_obstruction_search', {})
        events.append((e['ros_time'],d.get('source_stamp'),d.get('selection'),s.get('profile')))
        if d.get('selection') == 'obstruction_arc':
            profiles[s.get('profile')] += 1
    t = plant['t']
    yaw = np.rad2deg(np.unwrap(plant['yaw']))
    xy = np.column_stack((plant['x'],plant['y']))
    times = np.array([e[0] for e in events])
    clock = t + 1000 + result['start_time_s']
    indices = np.searchsorted(times, clock, side='right') - 1
    by_time = [events[max(0,k)] for k in indices]
    # Up to 0.30 s represents the actuator lease, including a brief missed cycle.
    live = (indices >= 0) & (clock-times[np.maximum(0,indices)] <= .30)
    searching = live & np.array([e[2] in ('obstruction_arc','obstruction_retreat','obstruction_yield') for e in by_time])
    arc = live & np.array([e[2]=='obstruction_arc' for e in by_time])
    best = dict(turn_deg=0.,net_m=0.,travel_m=0.,duration_s=0.)
    travel = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    start = 0
    for end in range(len(t)):
        if not searching[end]:
            start = end+1
            continue
        if end and by_time[end][1] != by_time[end-1][1]:
            start = end
        if not arc[end]:
            continue
        window = np.arange(max(start,np.searchsorted(t,t[end]-8.7)),end+1)
        delta = np.linalg.norm(xy[window]-xy[end],axis=1)
        eligible = window[arc[window] & (delta <= .20)]
        if len(eligible):
            i = eligible[np.argmax(abs(yaw[eligible]-yaw[end]))]
            angle = abs(yaw[i]-yaw[end])
            if angle > best['turn_deg']:
                best = dict(turn_deg=float(angle),net_m=float(np.linalg.norm(xy[end]-xy[i])),
                            travel_m=float(travel[end]-travel[i]),duration_s=float(t[end]-t[i]),
                            start_s=float(t[i]),end_s=float(t[end]))
    cfg=json.loads((p/'runtime_vehicle_params.json').read_text())
    model=PiperArmModel.from_parameters(cfg['remani_planner_node'])
    q=np.column_stack([plant['joint'+str(i)] for i in range(1,7)])
    body=model.body_spheres_batch(q,np.column_stack((xy,plant['yaw'])))
    rear=np.min(body[:,:,0]-body[:,:,3],axis=1)
    # Standing person is one axis-aligned box. Use only times actually observed.
    oi=np.searchsorted(obs['t'],t,side='right')-1
    front=obs['x']+obs['size_x']/2
    passed=(oi>=0) & (rear>front[np.maximum(oi,0)])
    return dict(trial=p.name, duration_s=result['elapsed_s'],goal_reached=result['goal_reached'],
                collision=result['collision_physical'],first_violation=result['first_violation'],
                fully_past_obstacle_at_s=(float(t[np.flatnonzero(passed)[0]]) if np.any(passed) else None),
                final_goal_error_m=result['goal_position_error_m'],min_external_gap_m=float(min(plant['external_gap_m'])),
                arc_heading_peak_deg=float(max(abs(yaw[arc]))) if np.any(arc) else None,
                worst_low_displacement=best,published_arc_profiles=dict(profiles),
                prefix=cfg['remani_planner_node'].get('mppi',{}).get('use_detour_prefix',False),
                kernel_sha256=json.loads((p/'experiment.json').read_text()).get('mppi_tree_sha256',{}).get('mppi/active_arm_mppi.py'))
if __name__ == '__main__':
    rows = [measure(root/n) for n in sys.argv[1:]]
    print(json.dumps(rows,indent=2))

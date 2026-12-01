import csv, json, math, sys
from pathlib import Path
from collections import Counter
import numpy as np

def measure(p, save=True):
    res=json.loads((p/'result.json').read_text())
    data=np.genfromtxt(p/'state.csv',delimiter=',',names=True)
    info=json.loads((p/'experiment.json').read_text())
    origin=1000+res['start_time_s']
    events=[]
    with (p/'control_events.jsonl').open() as fp:
        for l in fp:
            e=json.loads(l);e['t']=e['ros_time']-origin;events.append(e)
    finish=[e['t'] for e in events if e['kind']=='planner_finish' and e['data']]
    idx=int(np.argmax(np.abs(data['yaw'])))
    xyz=np.array([data['x'], data['y']]).T
    target=np.array([info['goal_x'],0.])
    errors=np.linalg.norm(xyz-target,axis=1)
    after = data['t'] >= finish[0]-.001 if finish else np.zeros(len(data),dtype=bool)
    held = early_settled = False
    if np.any(after):
        settled = data['t'] >= finish[0]+1.0
        parked = data['t'] >= max(finish[0],data['t'][-1]-1.)
        held = bool(data['t'][-1]-finish[0]>=1 and np.max(errors[after])<.10 and np.max(np.abs(data['yaw'][after]))<.15 and np.max(abs(data['v'][parked]))<.03 and np.max(abs(data['w'][parked]))<.05)
        early_settled = bool(np.any(settled) and np.max(np.abs(data['v'][settled]))<.03 and np.max(np.abs(data['w'][settled]))<.05)

    mppi=[(e['t'],e['data']) for e in events if e['kind']=='mppi_full']
    chosen=[(t,d.get('mode',d['state'])) for t,d in mppi if d['state']=='command_delivered']
    fall={'loaded':(p/'loaded_planner.json').exists(),'label':p.name,'scene':info.get('experiment_scene',info.get('scene')),
       'hardware':json.loads((p/'session.json').read_text())['hardware_connected'],
       'goal':bool(res['goal_reached']),'held':held,'stationary_throughout_after_finish_plus_1s':early_settled,'finish':finish,'error_m':res['goal_position_error_m'],
       'collision':res['collision_physical'],'gap':res['min_external_gap_m'],'length':res['base_path_length_m'],
       'yaw_abs':round(float(np.max(np.abs(data['yaw'])))*180/math.pi,2),'yaw_peak_time':float(data['t'][idx]),
       'min_y':round(float(np.min(data['y'])),3),'max_y':round(float(np.max(data['y'])),3),
       'modes':dict(Counter(m for t,m in chosen if not finish or t<finish[0])),
       'crossing_pace_delivered':sum(d['state']=='command_delivered' and d.get('selection')=='crossing_pace' for t,d in mppi),
       'last10_states':dict(Counter(d.get('mode',d.get('state')) for t,d in mppi if data['t'][-1]-10<t<=data['t'][-1])),
       'cancels':len([d for t,d in mppi if d['state']=='native_reference_cancelled']),
       'waypoints':[x.split('[FSM] ')[-1] for x in (p/'roslog/latest/remani_planner_node-2-stdout.log').read_text(errors='replace').splitlines() if 'side waypoint' in x]}
    obs=np.genfromtxt(p/'obstacles.csv',delimiter=',',names=True)
    cart=obs[obs['id']==1]; other=obs[obs['id']==2]
    if len(cart):
        fall['cart_y_extent_m']=[float(np.min(cart['y'])),float(np.max(cart['y']))]
        fall['cart_final_y_m']=float(cart['y'][-1])
        fall['cart_vy_mps_range']=[float(np.min(cart['vy'])),float(np.max(cart['vy']))]
    if len(other):
        fall['headon_first_s']=float(other['t'][0])
        idx=np.flatnonzero((other['x']-np.interp(other['t'],data['t'],data['x']))[:-1]*(other['x']-np.interp(other['t'],data['t'],data['x']))[1:]<=0)
        if len(idx):
            j=int(idx[0]);fall['headon_meeting_s']=float(other['t'][j])
            fall['headon_meeting_lateral_m']=float(abs(other['y'][j]-np.interp(other['t'][j],data['t'],data['y'])))
    if len(cart) and cart['vy'].any():
        rows=np.flatnonzero(cart['y'][1:]*cart['y'][:-1]<=0)
        if len(rows):fall['cross_s']=float(cart['t'][rows[0]])
    fall['all_requested_events']=fall['scene'] not in ('combined','sequential_traffic') or ('headon_meeting_s' in fall and 'cross_s' in fall and fall['cross_s'] < fall['headon_first_s'] < fall['headon_meeting_s'])
    fall['finish_holding_definition']='Formal finish, within 0.10 m / 0.15 rad throughout, and settled below 0.03 m/s and 0.05 rad/s in the last full second. Separate stationarity flag applies thresholds from finish +1s.'
    if save: (p/'comparison.json').write_text(json.dumps(fall,indent=2)+'\n')
    print(json.dumps({k:v for k,v in fall.items() if k not in ('modes','last10_states')}),flush=True)
    return fall

if __name__=='__main__':measure(Path(sys.argv[1]), '--readonly' not in sys.argv)

"""Full numerical run, including ordinary tracking, detour and terminal pose."""
from pathlib import Path
import sys,json
from types import SimpleNamespace
import numpy as np
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src/mm_remani/scripts/mppi'))
from native_reference import reference_polynomial

def audit(p):
    state=np.genfromtxt(p/'state.csv',names=True,delimiter=',')
    r=json.loads((p/'result.json').read_text())
    clock=1000.+r['start_time_s']+state['t']
    refs={};issued=[];finish=[]; goal=np.array([json.loads((p/'experiment.json').read_text()).get('goal_x_m',3.),0.])
    for line in (p/'control_events.jsonl').open():
        e=json.loads(line);d=e['data']; kind=e['kind']
        if kind=='native_trajectory':
            if isinstance(d,str):d=yaml.safe_load(d)
            if d['action']!=1:continue
            stamp=d['header']['stamp']; key=round(stamp['secs']+stamp['nsecs']*1e-9,6)
            rows=reference_polynomial(SimpleNamespace(trajectory=[SimpleNamespace(**s) for s in d['trajectory']],singul=d['singul']))
            refs.setdefault(key,{})[d['trajectory_id']]=(d['singul'],rows)
        elif kind=='mppi_full' and d.get('state')=='command_delivered':
            issued.append((e['ros_time'],d))
        elif kind=='planner_finish':finish.append(e)
        elif kind=='scene' and isinstance(d,dict) and len(d.get('goal',[]))>=2:
            goal=np.array(d['goal'][:2])
    routes={k:[v[i] for i in sorted(v)] for k,v in refs.items()}
    def route(d):
        return routes.get(round(d.get('source_stamp') or 0,6),[])
    def phase(d):
        t=d.get('native_phase')
        if t is None:return None,None
        for gear,rows in route(d):
            if t<=rows[-1,0]+1e-5:
                i=min(len(rows)-1,np.searchsorted(rows[:,0],t))
                return gear,float(np.degrees(rows[i,3]))
            t-=rows[-1,0]
        return None,None
    t_cmd=np.array([x[0] for x in issued]); idx=np.searchsorted(t_cmd,clock,side='right')-1
    yaw=np.degrees(np.arctan2(np.sin(state['yaw']),np.cos(state['yaw'])))
    peaks={}
    for i,j in enumerate(idx):
        if j<0 or clock[i]-t_cmd[j]>.30:continue
        cmd=issued[j][1]
        mode=cmd.get('mode','unknown')
        peaks[mode]=max(peaks.get(mode,0.),round(abs(float(yaw[i])),2))
    imax=np.argmax(np.abs(yaw))
    t,d=issued[max(0,idx[imax])];gear,ref_yaw=phase(d)
    def local(g):return np.linalg.norm(g[-1][1][-1,1:3]-goal)>.025
    rev={k:[0.,0.] for k in routes}
    total_reverse=float(np.sum(np.hypot(np.diff(state['x']),np.diff(state['y']))[state['v'][:-1]<-.01]))
    gears=[phase(cmd)[0] if cmd.get('mode')=='nominal' and cmd.get('reference_source')=='native_polynomial' else None for _,cmd in issued]
    for i,dist in enumerate(np.hypot(np.diff(state['x']),np.diff(state['y']))):
        j=idx[i]
        if j>=0 and clock[i]-t_cmd[j]<=.30 and gears[j]==-1:
            k=round(issued[j][1]['source_stamp'],6);rev[k][0]+=dist
            if state['v'][i]<-.01:rev[k][1]+=dist
    nlog=(p/'roslog/latest/remani_planner_node-2-stdout.log').read_text()
    route_data=[]
    for k,g in routes.items():
        route_data.append(dict(ref=k,gears=[e[0] for e in g],endpoint=g[-1][1][-1,1:3].round(3).tolist(),
                               local=bool(local(g)),tracked_reverse_m=round(rev[k][0],3),measured_reverse_m=round(rev[k][1],3)))
    return dict(trial=p.name,full_samples=len(yaw),max_abs_yaw_deg=round(abs(yaw[imax]),2),peak_signed_deg=round(yaw[imax],2),
           peak_t_s=round(state['t'][imax],3),peak_xy=[round(state['x'][imax],3),round(state['y'][imax],3)],
           mode=d['mode'],source=d.get('reference_source'),ref=d.get('source_stamp'),phase=d.get('native_phase'),gear=gear,
           reference_yaw_deg=ref_yaw,issued_age_s=round(clock[imax]-t,3),goal_xy=goal.tolist(),
           goal=r['goal_reached'],goal_error_m=r['goal_position_error_m'],collision=r['collision_physical'],violation=r['first_violation'],
           min_external_gap_m=round(float(min(state['external_gap_m'])),3),routes=route_data,
           max_abs_yaw_by_delivered_mode_deg=peaks,deployment_sha256=json.loads((p/'remani_planner_node_executed.json').read_text())['sha256'],
           horizon_m=yaml.safe_load((p/'planner_params.yaml').read_text())['/remani_planner_node/fsm/dynamic_replan_horizon'],
           native_terminal_reverse_local=sum(g[-1][0]<0 for g in routes.values() if local(g)),
           native_terminal_reverse_global=sum(g[-1][0]<0 for g in routes.values() if not local(g)),
           native_final_measured_reverse_m=round(sum(rev[k][1] for k,g in routes.items() if not local(g)),3),
           total_measured_reverse_m=round(total_reverse,3),planner_finish=finish,
           local_reverse_segments=sum(sum(gear<0 for gear,_ in g) for g in routes.values() if local(g)),
           local_measured_reverse_m=round(sum(rev[k][1] for k,g in routes.items() if local(g)),3),
           rejoin_log=[l.split('[FSM][DetourRejoin] ')[-1] for l in nlog.splitlines() if '[FSM][DetourRejoin]' in l])
if __name__=='__main__':
    print(json.dumps([audit(Path(p)) for p in sys.argv[1:]],indent=2,allow_nan=False))

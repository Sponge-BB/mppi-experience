"""Side-by-side observation, true obstacle motion, issued cap/command and actual use of a plan."""
import json, math, sys, re
from pathlib import Path
import numpy as np
import rosbag
WS = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(WS/'src/mm_remani/scripts/mppi'))
from native_reference import reference_polynomial

def trace(p):
    o=1000+json.loads((p/'result.json').read_text())['start_time_s']
    obs=np.genfromtxt(p/'obstacles.csv',delimiter=',',names=True)
    st=np.genfromtxt(p/'state.csv',delimiter=',',names=True)
    c=obs[obs['id']==1]
    cross,cross_tail=None,None
    if len(c) and max(abs(c['vy']))>.01:
        direction=np.sign(c['vy'][0])
        for points,key in [(c['y']*direction,'center'),(c['y']*direction-c['size_y']*.5,'tail')]:
            idx=np.flatnonzero((points[:-1]<0)&(points[1:]>=0))
            if len(idx):
                i=idx[0];t=np.interp(0,points[i:i+2],c['t'][i:i+2])
                if key=='center':cross=t
                else:cross_tail=t
    limits=[];plans={};first_hint=None
    with rosbag.Bag(str(p/'planning.bag')) as bag:
        for tp,m,bt in bag.read_messages(['/planning/safety_speed_limit','/planning/trajectory','/experiment/crossing_yield_hint']):
            t=round(bt.to_sec()-o,3)
            if tp.endswith('speed_limit'):
                limits.append([t,round(m.data,3), round(float(np.interp(t,st['t'],st['v'])),3)])
            elif tp.endswith('trajectory') and m.action==1:
                ns=m.header.stamp.to_nsec()
                plan=plans.setdefault(ns,dict(published_s=t,start_s=round(ns*1e-9-o,3),first_used_s=None, min_y_m=None,max_y_m=None))
                arr=reference_polynomial(m,step=.1)
                if len(arr):
                    lo=float(np.round(np.min(arr[:,2]),3));hi=float(np.round(np.max(arr[:,2]),3))
                    plan['min_y_m']=lo if plan['min_y_m'] is None else min(lo,plan['min_y_m'])
                    plan['max_y_m']=hi if plan['max_y_m'] is None else max(hi,plan['max_y_m'])
            elif tp.endswith('yield_hint') and first_hint is None and m.point.z>0:first_hint=t
    first_delivered_reduced=None
    for l in (p/'control_events.jsonl').open():
        e=json.loads(l);d=e['data']
        if e['kind']!='mppi_full' or d.get('state')!='command_delivered':continue
        t=round(e['ros_time']-o,3)
        for stamp,plan in plans.items():
            if plan['first_used_s'] is None and abs((d.get('source_stamp') or 0)-stamp*1.e-9)<1e-5: plan['first_used_s']=t
        lim=d.get('base_safety_speed_limit')
        if (first_hint is not None and first_delivered_reduced is None and t >= first_hint and lim is not None
            and 0.0 <= lim <= .06):
            first_delivered_reduced=dict(t=t,source=d.get('mode'),command_v=d.get('base_v'),cap=lim)
    result=dict(cart_start_s=None if len(c)==0 else round(float(c['t'][0]),3),cart_center_cross_s=cross,cart_tail_cross_s=cross_tail,
        first_hint_s=first_hint,first_delivered_with_006_cap=first_delivered_reduced,
        speed_limit_t_value_odom_v=limits,plans=list(plans.values()))
    recovered=[]; decisions=[]
    for l in (p/'roslog/latest/remani_planner_node-2-stdout.log').read_text(errors='replace').splitlines():
        match=re.search(r', ([0-9]+[.][0-9]+)\]: ',l)
        if not match:continue
        t=round(float(match.group(1))-o,3)
        restore=re.search(r'Restored (\d+) displaced tracked LiDAR hits',l)
        if restore:
            recovered.append([t,int(restore.group(1))])
        if '[CrossingRecovery]' in l:decisions.append([t,l.split('[CrossingRecovery]')[1].strip()])
    result['recorded_hit_restoration_notices']=recovered
    result['first_restoration_notice']=recovered[0] if recovered else None
    result['sum_of_logged_restored_hits']=sum(q[1] for q in recovered)
    result['slow_layer_decisions']=decisions
    (p/'decision_timeline.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
if __name__=='__main__':print(json.dumps(trace(Path(sys.argv[1]))))

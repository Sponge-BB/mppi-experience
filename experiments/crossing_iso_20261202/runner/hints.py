import json,sys
from pathlib import Path
import rosbag
import numpy as np

def hints(p):
    origin=1000+json.loads((p/'result.json').read_text())['start_time_s']
    spec=json.loads((p/'experiment.json').read_text())
    if 'experimental_observer' not in spec:return None
    pulses=[]; zeros=0
    with rosbag.Bag(str(p/'planning.bag')) as b:
        for _,m,t in b.read_messages(['/experiment/crossing_yield_hint']):
            if m.point.z>0:
                pulses.append([round(t.to_sec()-origin,3),round(m.point.x,3),round(m.point.y,3),round(m.point.z,3)])
            else:zeros+=1
    assert pulses or zeros
    ranges=[]
    for q in pulses:
        if ranges and q[0]-ranges[-1][-1][0] <= .24:ranges[-1].append(q)
        else:ranges.append([q])
    out=dict(cycles=len(pulses)+zeros,positive=len(pulses),ranges=[dict(first=r[0],last=r[-1],n=len(r)) for r in ranges])
    obs=np.genfromtxt(p/'obstacles.csv',delimiter=',',names=True)
    c=obs[obs['id']==1];e=spec['experiment_scene']
    out['scene']=e
    if len(c) and e in ('combined','crossing','mirror'):
        out['after_cart_departure_pulses']=[q for q in pulses if q[0]>c['t'][-1]+.25]
        out['last_cart_recorded_s']=float(c['t'][-1])
    if len(c) and e=='stopped':
        stationary=c[np.abs(c['vy'])<1.e-5]
        assert len(stationary)>0
        out['stationary_from_s']=float(stationary['t'][0])
        out['pulses_after_stop_800ms']=[q for q in pulses if q[0]>stationary['t'][0]+.80]
    if e=='static':out['non_translating_object_positive_pulses']=len(pulses)

    (p/'crossing_hint_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    return out
if __name__=='__main__':print(hints(Path(sys.argv[1])))

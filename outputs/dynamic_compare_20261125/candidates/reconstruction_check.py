#!/usr/bin/python3
"""Compare alternative candidates on a reconstructed point surface.
Real recorded base/arm and actor poses, simplified constant forward reference and
synthetic unoccluded surface on an empty ESDF. The recorded closed loop is scored
separately. Run with the production devel/lib on LD_LIBRARY_PATH.
"""
from pathlib import Path
import csv, json, sys
import numpy as np
from scipy.spatial import cKDTree
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('version',choices=['v1','v2','v3'])
version=parser.parse_args().version
root=Path(__file__).resolve().parents[3]
run=root/'outputs/rviz_pure_crossing/run95'
sys.path[:0]=[str(Path(__file__).resolve().parent/version), str(root/'src/mm_remani/scripts/mppi')]
from active_arm_mppi import Snapshot, WholeBodyMPPI
from active_arm_model import PiperArmModel
j=json.loads((run/'runtime_vehicle_params.json').read_text())
c=j['whole_body_mppi']
m=PiperArmModel.from_parameters(j['remani_planner_node'],root/'src/my_description/robot/mm.urdf',root/'src/mm_remani/config/mppi_shoulder_wrist_proxy.json')
m.lower[5]=max(m.lower[5],-.35); m.upper[5]=min(m.upper[5],.35)
k=WholeBodyMPPI(m,c['base_limits'],(m.lower,m.upper,c['arm_velocity'],c['arm_acceleration']),c['postures'],horizon=c['horizon'],step=1./c['rate_hz'],random_samples=c['random_samples'])
slist=list(csv.DictReader((run/'state.csv').open()))
obs=list(csv.DictReader((run/'obstacles.csv').open()))
def state(t):
    z=min(slist,key=lambda r:abs(float(r['t'])-t))
    return np.array([float(z[f]) for f in ('x','y','yaw','v','w',*[f'joint{i}' for i in range(1,7)],*[f'dq{i}' for i in range(1,7)])])
def shape(x,y,z,vx,vy):
    offsets=np.stack(np.meshgrid(np.linspace(-.19,.19,3),np.linspace(-.19,.19,3),np.linspace(-.78,.78,10)),axis=-1).reshape(-1,3)
    return np.array([vx,vy,0.]), cKDTree(offsets+[x,y,z])
def inputs(t,x,y,z,vx,vy):
    s=state(t); t0=1000+t
    h=np.zeros(32);h[[3,4,11,15,16,18,19,26,28]]=[t0,1,.05,.4,1.5,t0,1,.25,1];h[8:11]=[-2,-2,-1]
    field=np.full((100,100,90),5.)
    sn=Snapshot(h,field,[shape(x,y,z,vx,vy)],True,(1,))
    samples=np.tile([s[0],s[1],s[2],.24,0,.24],(k.H+1,1));samples[:,0]+=.24*np.arange(k.H+1)*k.dt
    tracking=dict(gear=1,resume_distance=.05,base_samples=samples,yaw_hold_speed=.04,identity=(1,1))
    return s,sn,tracking
def one(t,actor):
    s,sn,tr=inputs(t,*actor)
    return k.measured_crossing(s,sn,1000+t,tr)
t=5.2
r=min(obs,key=lambda row:abs(float(row['t'])-t))
x,y,vx,vy=(float(r[key]) for key in ('x','y','vx','vy'))
def identity(value):
    return value[0] if isinstance(value,tuple) else value
assert identity(one(t,(x,y,.78,vx,vy)))==1
assert identity(one(t,(x,-y,.78,vx,-vy)))==1
assert one(t,(x+.1,0,.78,-.42,0)) is None
assert one(t,(x,.9,.78,0,.42)) is None
assert one(t,(x,-.2,2.3,0,.42)) is None
assert one(t,(x,-.2,.78,0,0)) is None
assert one(t,(-1.,-.2,.78,0,.42)) is None
s0,sn0,tr0=inputs(t,x,y,.78,vx,vy)
time0=1000+t
assert k.measured_crossing(s0,sn0,time0+.5,tr0) is None
sn0.header[19]=0
assert k.measured_crossing(s0,sn0,time0,tr0) is None
cases=['crossing','opposite crossing','head-on','departing','overhead','stationary','behind','stale','invalid']
if version=='v3':
    s0,sn0,tr0=inputs(t,x,y,.78,vx,vy)
    sn0.groups.append(shape(x,-y,.78,vx,-vy))
    sn0.track_ids=(1,2)
    assert k.measured_crossing(s0,sn0,time0,tr0) is None
    cases.append('ambiguous opposite tracks')
results=[]
for t in (4.65,4.86,5.20,5.80,6.40,7.05,8.20,9.20,10.20):
    r=min(obs,key=lambda row:abs(float(row['t'])-t));x,y,vx,vy=(float(r[q]) for q in ('x','y','vx','vy'))
    s,sn,tr=inputs(t,x,y,.78,vx,vy)
    reference=tr['base_samples'][:,:4];arm_reference=np.tile(s[5:11],(k.H,1))
    pp,i=k.plan(s,reference,arm_reference,sn,1000+t,tr)
    results.append(dict(t=t,y=y,mode=i.get('mode'),selection=i.get('selection'),action=pp[0][0,:2].tolist() if pp else None))
print(json.dumps(dict(reconstruction='recorded joints/base and actor poses; synthetic surfaces and forward reference; empty static map',version=version,gates_checked=cases,samples=results),indent=2))

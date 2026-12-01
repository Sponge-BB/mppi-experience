"""Replay the three saved scans and compare native candidate times and stopping distances.

Run with the workspace ROS environment sourced; no ROS master or devices are used.
"""
import json
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import rosbag
from scipy.spatial.transform import Rotation
WS=Path(__file__).resolve().parents[3]
RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN.parent))
from replay_stationary_margin import wire,Snapshot,PiperArmModel
from active_arm_mppi import WholeBodyMPPI,wrap
sys.path.insert(0,str(WS/'src/mm_remani/scripts'))
from dynamic_rviz_scene import box_gaps
params=json.loads((RUN/'runtime_vehicle_params.json').read_text());cfg=params['whole_body_mppi']
model=PiperArmModel.from_parameters(params['remani_planner_node'])
model.lower[5]=max(model.lower[5],-.35);model.upper[5]=min(model.upper[5],.35)
k=WholeBodyMPPI(model,cfg['base_limits'],(model.lower,model.upper,cfg['arm_velocity'],cfg['arm_acceleration']),cfg['postures'],horizon=cfg['horizon'],step=1./cfg['rate_hz'],random_samples=cfg['random_samples'],arm_position_servo=cfg['arm_position_servo'])
want=[1070.,1080.,1100.];frames={};joints=odom=None
previous=None
last_joint=None; dq=np.zeros(6)
with rosbag.Bag(str(RUN/'planning.bag')) as bag:
 for topic,m,t in bag.read_messages(['/mppi/collision_snapshot','/sim/odom','/sim/urdf_joint_states']):
  if t.to_sec()>max(want)+.3: break
  if topic.endswith('odom'):
   q=m.pose.pose.orientation;yaw=Rotation.from_quat([q.x,q.y,q.z,q.w]).as_euler('xyz')[2]
   odom=np.array([m.pose.pose.position.x,m.pose.pose.position.y,yaw,m.twist.twist.linear.x,m.twist.twist.angular.z])
  elif topic.endswith('states'):
   joints=np.asarray(m.position[:6]);stamp=m.header.stamp.to_sec()
   if last_joint is not None and stamp>last_joint[0]:dq=(joints-last_joint[1])/(stamp-last_joint[0])
   last_joint=(stamp,joints)
  else:
   data=m.data
   if previous is None and not data[20]:continue
   previous=Snapshot.decode(data,previous)
   stamp=next((w for w in want if w not in frames and t.to_sec()>=w),None)
   if stamp:
    frames[stamp]=(t.to_sec(),np.r_[odom,joints,dq],replace(previous,hold_obstacle_endpoint_in_preview=True))

NATIVE_SAMPLER = '#include <ompl/base/spaces/DubinsStateSpace.h>\n#include <ompl/base/ScopedState.h>\n#include <iostream>\n#include <iomanip>\n#include <cmath>\nnamespace ob=ompl::base;\nint main(int argc,char**v) {\n  for(double r:{.1,.2,.4}) for(int gear:{1,-1}) {\n    auto ss=std::make_shared<ob::DubinsStateSpace>(r);ob::ScopedState<> a(ss),b(ss),p(ss);\n    const double off=gear<0?M_PI:0;for(int i=0;i<3;++i)a[i]=std::stod(v[i+1]);a[2]+=off;b[0]=3;b[1]=0;b[2]=off;\n    const double d=ss->distance(a(),b());int n=std::max(5,int(std::ceil(d/.008)));\n    for(int j=0;j<=n;++j){ss->interpolate(a(),b(),double(j)/n,p());std::cout<<std::setprecision(12)<<r<<" "<<gear<<" "<<d<<" "<<p[0]<<" "<<p[1]<<" "<<std::remainder(p[2]-off,2*M_PI)<<"\\n";} }\n}\n'

import subprocess
import tempfile
with tempfile.TemporaryDirectory(prefix='remani-withdrawn-geometry-') as folder:
 binary=Path(folder)/'dense'
 cpp=Path(folder)/'dense.cpp'
 cpp.write_text(NATIVE_SAMPLER)
 flags=subprocess.check_output(['pkg-config','--cflags','--libs','ompl'],text=True).split()
 subprocess.run(['g++',str(cpp),'-o',str(binary),*flags],check=True)
 result=[]
 target=np.array([0.,.520980782,-1.04890797,-.000034906585,.947294905,.000052359878])
 for now,state,snap in frames.values():
  paths=np.loadtxt(subprocess.check_output([str(binary),*map(str,state[:3])],text=True).splitlines())
  for r,g in np.unique(paths[:,:2],axis=0):
   path=paths[(paths[:,0]==r)&(paths[:,1]==g)]; states=np.tile(state,(len(path),1));states[:,:3]=path[:,3:]
   f=np.linspace(0.,1.,len(path))[:,None];states[:,5:11]=(1.-f)*state[5:11]+f*target
   s=k.spheres(states); strict=replace(snap,hold_obstacle_endpoint_in_preview=False)
   d=path[0,2]/(len(path)-1);dw=np.diff(np.unwrap(states[:,2])); wheel=.8*.07*3.28
   dt=np.maximum(np.maximum(d/.14,np.abs(dw)/.35),(d+.185*np.abs(dw))/wheel)
   T=np.r_[0,np.cumsum(dt)]; h=1.5; ts=snap.header[18]
   future=strict.query(s,ts+h-1e-7)[0];i=int(np.argmin(future))
   row=dict(scan_stamp=float(ts),validation_now=now,radius=r,gear=int(g),path_m=path[0,2],duration_s=T[-1],fixed=dict(worst=float(future[i]),at_fraction=float(i/(len(path)-1)),execution_s=float(T[i]),start=float(future[0]),end=float(future[-1])))
   for scale in [1.,.5]:
    age=now-ts+T/scale;mask=age<=h
    at_bound=state.copy();at_bound[0]=np.interp(h,age,states[:,0]);at_bound[1]=np.interp(h,age,states[:,1]);at_bound[2]=np.interp(h,age,np.unwrap(states[:,2]));at_bound[5:11]=(1.-np.interp(h,age,f[:,0]))*state[5:11]+np.interp(h,age,f[:,0])*target
    end_gap=float(strict.query(k.spheres(at_bound[None]),ts+h-1.e-7)[0][0])
    aligned=strict.query(s[mask],ts+age[mask])[0];held=strict.query(s,ts+np.minimum(age,h-1e-7))[0]
    row['time_scale_'+str(scale)]=dict(valid_prefix_m=d*(sum(mask)-1),min_valid=min(end_gap,float(aligned.min())),exact_horizon_gap=end_gap,min_with_held_all=float(held.min()))
   first=np.zeros(8);first[0]=g*d/dt[0];first[1]=dw[0]/dt[0]
   brake=k.position_lease_brake_states(state,first,lease=.30) if k.arm_position_servo else k.lease_brake_states(state,first[None],lease=.30)
   row['first_command']=first[:2].tolist(); row['lease_brake_gap']=float(strict.query(k.spheres(brake),now+k.collision_dt*np.arange(len(brake)))[0].min())
   result.append(row)
 (RUN/'native_withdrawn_time_alignment.json').write_text(json.dumps(result,indent=2)+'\n')
 for row in result[:6]:print(row)

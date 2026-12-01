"""Check the native position/yaw clock-release gate after a hypothetical near-goal handoff."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import rosbag
import rospy
from scipy.spatial import cKDTree

parser=argparse.ArgumentParser()
parser.add_argument('--workspace',type=Path,default=Path.cwd())
parser.add_argument('--version',default='20261127-124223-detour-diagonal-rejoin')
parser.add_argument('--output',type=Path,required=True)
opt=parser.parse_args()
ws=opt.workspace.resolve()
p=ws/'outputs/real_detour_repair_20261127/delivery_center_1'
before_tree=ws/'rollback'/opt.version/'files'
script_roots=[before_tree/'src/mm_remani/scripts',ws/'src/mm_remani/scripts']
sys.path[:0]=[str(path) for root in script_roots for path in (root/'mppi',root)]

from active_arm_mppi import Snapshot,WholeBodyMPPI
from active_arm_model import PiperArmModel
from whole_body_mppi import checked_first_step,base_command

def adapter_type(name,version):
    path=ws if version=='workspace' else ws/'rollback'/version/'files'
    fp=Path(version) if Path(version).is_file() else path/'src/mm_remani/scripts/mppi/native_reference_adapter.py'
    spec=importlib.util.spec_from_file_location(name,fp)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.NativeReferenceAdapter,hashlib.sha256(fp.read_bytes()).hexdigest()

cfg=json.loads((p/'runtime_vehicle_params.json').read_text());m=PiperArmModel.from_parameters(cfg['remani_planner_node'])
m.lower[5],m.upper[5]=max(m.lower[5],-.35),min(m.upper[5],.35);cfg=cfg['whole_body_mppi']
def kernel():
    return WholeBodyMPPI(m,cfg['base_limits'],(m.lower,m.upper,cfg['arm_velocity'],cfg['arm_acceleration']),
                         cfg['postures'],horizon=cfg['horizon'],step=1./cfg['rate_hz'],random_samples=cfg['random_samples'])
def wire(msg):
    d=msg[1];o=4
    for _ in range(struct.unpack_from('<I',d)[0]):
        o+=12+struct.unpack_from('<I',d,o)[0]
    return np.frombuffer(d,'<f8',count=struct.unpack_from('<I',d,o+4)[0],offset=o+8)
events=[e for e in map(json.loads,(p/'control_events.jsonl').open())
        if e['kind']=='mppi_full' and 1068.<e['ros_time']<1121]
entry=next(e for e in events if e['data'].get('selection')=='obstruction_arc'
           and e['data']['base_obstruction_search'].get('profile') in ('alongside','cautious_alongside'))
probes=[e for e in events if e['ros_time']>entry['ros_time']]
want={int(c['snapshot_header'][2]) for e in [entry]+probes for k,c in (e['data'].get('candidate_diagnostics') or {}).items() if k in ('capture_inputs','checked_inputs') and c}
snap={};odom={};joints={};traj=[];progress_msgs=[];hints=[];prev=None
with rosbag.Bag(str(p/'planning.bag')) as b:
    for topic,msg,t in b.read_messages(['/sim/odom','/sim/urdf_joint_states','/planning/trajectory','/mm_controller_node/trajectory_progress','/planning/mppi_base_obstruction']):
        if t.to_sec()>1121.:
            break
        if topic.endswith('odom'):
            o=msg.pose.pose;q=o.orientation
            odom[round(msg.header.stamp.to_sec(),6)]=[o.position.x,o.position.y,np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),msg.twist.twist.linear.x,msg.twist.twist.angular.z]
        elif topic.endswith('joint_states'):joints[round(msg.header.stamp.to_sec(),6)]=(msg.position[:6],msg.velocity[:6])
        elif topic.endswith('trajectory_progress'):progress_msgs.append(msg)
        elif topic.endswith('base_obstruction'):hints.append((t.to_sec(),msg))
        elif msg.action==1 and t.to_sec()>1060.:traj.append(msg)
    for _,msg,t in b.read_messages(['/mppi/collision_snapshot'],raw=True):
        if t.to_sec()>1121.:
            break
        arr=wire(msg)
        if prev is None and not arr[20]:
            continue
        prev=Snapshot.decode(arr,prev)
        if int(arr[2]) in want:snap[int(arr[2])]=prev
times=np.array(sorted(joints));qs=np.array([joints[t][0] for t in times]);vqs=np.gradient(qs,times,axis=0)
def inputs(ev,key):
    d=ev['candidate_diagnostics'][key];bt=round(d['base_stamp'],6);jt=round(d['joint_stamp'],6)
    q,v=joints[jt]
    return np.r_[odom[bt],q,v if len(v)==6 else vqs[np.searchsorted(times,jt)]],d['checked_at'],snap[int(d['snapshot_header'][2])]
def progress(a,t,phase,scale,offset=0.):
    msg=SimpleNamespace(vector=SimpleNamespace(x=a.native.start,y=phase,z=scale),
                        header=SimpleNamespace(stamp=rospy.Time.from_sec(t+offset)))
    return a.feed_progress(msg,t)




factory,sha=adapter_type('frozen_endpoint',opt.version);k=kernel();a=factory(k,k,continue_observed_detour=True);a.active=True;a.goal_stamp=1002.;a.revision=12;a.goal_pose=np.array([3.,0.,0.])
for mm in traj:
 a.native.feed(mm,mm.header.stamp.to_sec());a.arm_pieces.extend((piece.duration,np.asarray(piece.data).reshape((8,8),order='F')[2:]) for piece in mm.trajectory)
assert len(traj)==1 and np.linalg.norm(a.native.refs[0][-1,:2]-a.goal_pose[:2])<1e-6
pi=hi=0
def sources(now):
 global pi,hi
 while pi<len(progress_msgs) and progress_msgs[pi].header.stamp.to_sec()<=now:
  msg=progress_msgs[pi];pi+=1;a.feed_progress(msg,msg.header.stamp.to_sec())
 while hi<len(hints) and hints[hi][0]<=now:
  at,msg=hints[hi];hi+=1;a.feed_base_obstruction(msg,at)
chosen=[e for e in probes if 1077<e['ros_time']<1117.4 and e['data'].get('pass_guidance',{}).get('remaining',1)==0]
first=chosen[0]['data']
phase=first['native_phase']
tt=phase
for piece in traj[0].trajectory:
 if tt<=piece.duration:break
 tt-=piece.duration
coeff=np.asarray(piece.data).reshape((8,8),order='F')[:,::-1]
ref=(coeff@np.array([tt**i for i in range(8)]))[:2]
velocity=(coeff[:,1:]@np.array([i*tt**(i-1) for i in range(1,8)]))[:2]
ry=np.arctan2(traj[0].singul*velocity[1],traj[0].singul*velocity[0])
x,firstt,_=inputs(first,'capture_inputs');start=x.copy();delta=start[:2]-[3,0];start[:2]=np.array([3.,0.])+delta*.045/np.linalg.norm(delta);start[3:5]=0
state=start.copy(); lastt=firstt;last_cmd=np.zeros(8);track=[];rejected=0
def evolve(z,u,interval):
 left=max(0,interval)
 while left>.00001:
  step=min(.02,left);z=k.advance(z,np.asarray(u),dt=step);left-=step
 return z
for ev in chosen:
 e=ev['data'];orig,t,s=inputs(e,'capture_inputs');yo,tc,sc=inputs(e,'checked_inputs');state=evolve(state,last_cmd,t-lastt);sources(t)
 a.clock=lambda:t;a.base_speed_limit=e.get('base_safety_speed_limit')
 r,info=a.plan(state,None,None,replace(s,hold_obstacle_endpoint_in_preview=True),t)
 u=last_cmd*0;flag=None
 if r:
  u=r[0][0].copy();u[:2]=base_command(u,k.limits)
  if a.base_speed_limit is not None:u[0]=np.clip(u[0],-a.base_speed_limit,a.base_speed_limit)
  try:
   z=checked_first_step(k,state,u,s,t,a.detour_hit(t,s,state),forecast_timing={});assert max(abs(z[5:11]-state[5:11]))<=.03
   latest=evolve(state,last_cmd,tc-t);sources(tc)
   z=checked_first_step(k,latest,u,sc,tc,a.detour_hit(tc,sc,latest),forecast_timing={});assert max(abs(z[5:11]-latest[5:11]))<=.03
   flag='pass'
  except Exception as ex:flag=repr(ex);u*=0
 if flag!='pass':rejected+=1
 lastt=t;last_cmd=u
 poserr=np.linalg.norm(state[:2]-ref);yawerr=abs((state[2]-ry+np.pi)%(2*np.pi)-np.pi)
 track.append([t,poserr,yawerr,np.linalg.norm(state[:2]-[3,0]),*state[:5],*u[:2]])
 if poserr<=.05 and yawerr<=.15:
  break
tr=np.array(track)
closest=tr[np.argmin(tr[:,1])]
matches=(tr[:,1]<=.05)&(tr[:,2]<=.15)
assert np.allclose([e['data']['native_phase'] for e in chosen],phase)
data=dict(version=opt.version,adapter_sha256=sha,
 trial=str(p.relative_to(ws)), real_hardware=False,
 source_sha256={f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in ('planning.bag','control_events.jsonl','runtime_vehicle_params.json')},
 goal_xy_m=a.goal_pose[:2].tolist(),native_duration_s=a.native.times[0][-1],frozen_phase_s=phase,
 native_reference_xy_m=ref.tolist(),native_reference_yaw_rad=ry,
 separation_goal_to_frozen_native_m=np.linalg.norm(a.goal_pose[:2]-ref),
 original_measured_start=x[:5].tolist(),counterfactual_start=start[:5].tolist(),
 goal_distance_at_start_m=np.linalg.norm(start[:2]-a.goal_pose[:2]),
 elapsed_s=tr[-1,0]-tr[0,0],computed_cycles=len(track),dual_map_checks_passed=len(track)-rejected,
 base_release_position_m=.05,base_release_yaw_rad=.15,simultaneous_release_cycles=int(matches.sum()),
 minimum_goal_distance_m=float(tr[:,3].min()),minimum_frozen_position_error_m=float(tr[:,1].min()),
 frozen_yaw_error_at_closest_position_rad=closest[2],minimum_frozen_yaw_error_rad=float(tr[:,2].min()),
 last_measured_model_state=tr[-1,4:9].tolist(),
 method=('Use a hypothetical resting base 4.5 cm from the goal on the observed approach ray, at its actual measured initial heading, '
         'with the recorded native controller still frozen. Suppress the empty pass-tail target. Call the archived original MPPI '
         'on this recursively integrated whole-body state at the capture stamp; model the previous command until the recorded '
         'latest check, and reject any candidate failing either recorded scan, full lease/braking checks, or 0.03-rad joint lead. '
         'The 20ms-bounded base/arm integration between capture stamps assumes successful command dispatch. Monitor the native '
         'position/yaw base-release gate using the recorded reference polynomial. This is a local fixed-observation counterfactual '
         'of an isolated simulator bag, not a ROS closed loop or a real vehicle validation.'))
opt.output.write_text(json.dumps(data,indent=2,ensure_ascii=False,default=float)+'\n')
print(data['elapsed_s'],data['computed_cycles'],data['dual_map_checks_passed'],data['minimum_frozen_position_error_m'],data['minimum_frozen_yaw_error_rad'],data['simultaneous_release_cycles'])

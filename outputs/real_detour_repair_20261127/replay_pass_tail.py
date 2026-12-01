"""Re-evaluate the premature inward-turn commands in the first roadside closed loop."""
from pathlib import Path
import json,sys,struct,importlib.util
from dataclasses import replace
import numpy as np,rosbag
out=Path(__file__).resolve().parent
ws=out.parents[1]
p=out/'final_side'
sys.path[:0]=[str(ws/'src/mm_remani/scripts/mppi'),str(ws/'src/mm_remani/scripts')]
from active_arm_mppi import Snapshot,WholeBodyMPPI
from active_arm_model import PiperArmModel
from whole_body_mppi import checked_first_step,base_command
def cls(name,fp):
 mod=importlib.util.module_from_spec(spec:=importlib.util.spec_from_file_location(name,str(fp)));spec.loader.exec_module(mod);return mod.NativeReferenceAdapter
archive=ws/'rollback/20261127-115704-detour-pass-tail'
adapter_path='src/mm_remani/scripts/mppi/native_reference_adapter.py'
classes={'orig':cls('orig',archive/'before'/adapter_path),'work':cls('work',archive/'files'/adapter_path)}
cfg=json.loads((p/'runtime_vehicle_params.json').read_text());m=PiperArmModel.from_parameters(cfg['remani_planner_node']);m.lower[5],m.upper[5]=max(m.lower[5],-.35),min(m.upper[5],.35);cfg=cfg['whole_body_mppi']
def kernel():return WholeBodyMPPI(m,cfg['base_limits'],(m.lower,m.upper,cfg['arm_velocity'],cfg['arm_acceleration']),cfg['postures'],horizon=cfg['horizon'],step=1./cfg['rate_hz'],random_samples=cfg['random_samples'])
def wire(msg):
 d=msg[1];o=4
 for i in range(struct.unpack_from('<I',d)[0]):o+=12+struct.unpack_from('<I',d,o)[0]
 return np.frombuffer(d,'<f8',count=struct.unpack_from('<I',d,o+4)[0],offset=o+8)
events=[y for y in map(json.loads,(p/'control_events.jsonl').open()) if y['kind']=='mppi_full' and 1031.66<y['ros_time']<1042.51]
entry=next(x for x in events if x['data'].get('selection')=='obstruction_arc' and x['data']['base_obstruction_search'].get('profile') in ['alongside','cautious_alongside'] and abs(x['data']['base_v'])>1e-4)
probes=[x for x in events if x['data'].get('selection')=='detour_rejoin' and x['data']['pass_guidance']['stage']=='pass_tail']
want={int(c['snapshot_header'][2]) for e in [entry]+probes for c in [e['data']['candidate_diagnostics']['capture_inputs'],e['data']['candidate_diagnostics']['checked_inputs']]}
snap={};odom={};joints={};traj=[];prev=None
with rosbag.Bag(str(p/'planning.bag')) as b:
 for topic,msg,t in b.read_messages(['/sim/odom','/sim/urdf_joint_states','/planning/trajectory']):
  if t.to_sec()>1042.8:break
  if topic.endswith('odom'):
   o=msg.pose.pose;q=o.orientation;odom[round(msg.header.stamp.to_sec(),6)]=[o.position.x,o.position.y,np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),msg.twist.twist.linear.x,msg.twist.twist.angular.z]
  elif topic.endswith('joint_states'):joints[round(msg.header.stamp.to_sec(),6)]=(msg.position[:6],msg.velocity[:6])
  elif msg.action==1 and msg.header.stamp.to_sec()>1030:traj.append(msg)
 for _,msg,t in b.read_messages(['/mppi/collision_snapshot'],raw=True):
  if t.to_sec()>1042.8:break
  arr=wire(msg)
  if prev is None and not arr[20]:continue
  prev=Snapshot.decode(arr,prev)
  if int(arr[2]) in want:snap[int(arr[2])]=prev
times=np.array(sorted(joints));qs=np.array([joints[t][0] for t in times]);vqs=np.gradient(qs,times,axis=0)
def inputs(ev,key):
 d=ev['candidate_diagnostics'][key];bt=round(d['base_stamp'],6);jt=round(d['joint_stamp'],6)
 q,v=joints[jt];v=v if len(v)==6 else vqs[np.searchsorted(times,jt)]
 return np.r_[odom[bt],q,v],d['checked_at'],snap[int(d['snapshot_header'][2])]
rows=[]
for name,cls_ in classes.items():
 k=kernel();ad=cls_(k,k,continue_observed_detour=True);ad.active=True
 for mm in traj:
  ad.native.feed(mm,mm.header.stamp.to_sec());ad.arm_pieces.extend((piece.duration,np.asarray(piece.data).reshape((8,8),order='F')[2:]) for piece in mm.trajectory)
 def progress(e,t):ad.progress=(t,e['native_phase'],e['native_time_scale'])
 en=entry['data'];es,et,ef=inputs(en,'checked_inputs');progress(en,et);ad.mark_detour_delivered(et,ef,es,'left',1)
 for ev in probes:
  e=ev['data'];x,t,s=inputs(e,'capture_inputs');progress(e,t);g=ad.pass_guidance_at(t,s,x);assert g
  phase,scale,_=ad._phase(t);block=np.searchsorted([b[-1] for b in ad.native.times],phase)
  ref=ad._base_samples(phase,scale,x[2],block);arm=ad._arm_samples(phase+scale*k.dt*np.arange(1,k.H+1))
  ctx=dict(gear=1,identity=(1,1),resume_distance=ad.resume_distance,yaw_hold_speed=ad.yaw_hold_speed,base_speed_limit=e.get('base_safety_speed_limit'),base_samples=ref,pass_guidance=g)
  result,info=k.plan(x,ref[:,:4],arm,replace(s,hold_obstacle_endpoint_in_preview=True),t,tracking=ctx)
  checked,ct,cf=inputs(e,'checked_inputs');flag=None;cmd=None
  if result is not None:
   u=result[0][0].copy();u[:2]=base_command(u,k.limits);vmax=e.get('base_safety_speed_limit')
   if vmax is not None: u[0]=np.clip(u[0],-vmax,vmax)
   cmd=u[:2].tolist()
   try:
    pred=checked_first_step(k,checked,u,cf,ct,None,forecast_timing={})
    flag='pass' if max(abs(pred[5:11]-checked[5:11]))<=.03 else 'arm_lead'
   except ValueError as ex:flag=str(ex)
  rows.append(dict(version=name,cycle=ev['ros_time'],entry=es[:3].tolist(),pose=x[:3].tolist(),recorded_target=e['pass_guidance']['target'],reconstructed_target=g['target'],recorded_w=e['base_w'],replay_command=cmd,selected=info.get('selection'),latest_checked_lease_brake=flag))
print(json.dumps(rows,indent=2));(out/'tail_frames.json').write_text(json.dumps(rows,indent=2))

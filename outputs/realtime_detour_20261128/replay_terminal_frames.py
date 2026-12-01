from dataclasses import replace
from pathlib import Path
from collections import Counter,defaultdict,deque
import json,csv,math,sys,os
import rosbag,numpy as np,yaml
ws=Path.cwd();src=ws/'src/mm_remani/scripts';sys.path[:0]=[str(src),str(src/'mppi')]
from active_arm_mppi import Snapshot,SnapshotCacheMiss,WholeBodyMPPI
from active_arm_model import PiperArmModel
from native_reference_adapter import NativeReferenceAdapter
from whole_body_mppi import checked_first_step,base_command
p=ws/'outputs/realtime_detour_20261128/standing_repeat'
cfg=json.loads((p/'runtime_vehicle_params.json').read_text())
cp=cfg['whole_body_mppi']
model=PiperArmModel.from_parameters(cfg['remani_planner_node'],ws/'src/my_description/robot/mm.urdf',ws/'src/mm_remani/config/mppi_shoulder_wrist_proxy.json')
model.lower[5],model.upper[5]=-.35,.35
k=WholeBodyMPPI(model,cp['base_limits'],(model.lower,model.upper,cp['arm_velocity'],cp['arm_acceleration']),cp['postures'],horizon=cp['horizon'],step=1/cp['rate_hz'],random_samples=cp['random_samples'])
clock=[0.]
a=NativeReferenceAdapter(k,k,clock=lambda:clock[0],continue_observed_detour=True)
prev_joint=None;od={};js={};source=[];scans={};previous=None;last_keep=-1
with rosbag.Bag(str(p/'planning.bag')) as bag:
 for name,m,time in bag.read_messages(['/sim/odom','/sim/urdf_joint_states','/sim/navigation_goal','/planning/trajectory','/mm_controller_node/trajectory_progress','/planning/safety_speed_limit','/planning/mppi_base_obstruction','/sim/cmd_vel']):
  t=time.to_sec()
  if name.endswith('/odom'):
   pp=m.pose.pose; q=pp.orientation
   od[round(m.header.stamp.to_sec(),6)]=[pp.position.x,pp.position.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),m.twist.twist.linear.x,m.twist.twist.angular.z]
  elif name.endswith('joint_states'):
   ix=[m.name.index('joint%d'%i) for i in range(1,7)]
   jt=m.header.stamp.to_sec();q=np.array([m.position[i] for i in ix])
   dq=(q-prev_joint[1])/(jt-prev_joint[0]) if prev_joint and jt>prev_joint[0] else np.zeros(6)
   js[round(jt,6)]=q.tolist()+dq.tolist()
   prev_joint=jt,q
  else:source.append((t,name,m))
 rows=[x for x in map(json.loads,(p/'control_events.jsonl').open()) if x['kind']=='mppi_full' and x['ros_time']>1008]
 chosen=[next(x for x in rows if x['ros_time']>=1000+t) for t in (75.,95.,121.)]
 keep=set()
 for x in chosen:
  d=x['data']['candidate_diagnostics']
  keep.update(int(d[key]['snapshot_header'][2]) for key in ['capture_inputs','checked_inputs'])
 for name,m,t in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
  try:previous=Snapshot.decode(np.frombuffer(m[1],dtype='<f8',offset=12),previous)
  except SnapshotCacheMiss:continue
  seq=int(previous.header[2])
  if seq in keep:scans[seq]=previous
events=deque(source)
def adopt(t):
 while events and events[0][0]<=t:
  when,name,m=events.popleft()
  if name.endswith('/navigation_goal'):a.feed_goal(m,when)
  elif name.endswith('/trajectory'):a.feed_trajectory(m,when)
  elif name.endswith('trajectory_progress'):a.feed_progress(m,when)
  elif name.endswith('base_obstruction'):a.feed_base_obstruction(m,when)
  elif name.endswith('safety_speed_limit'):a.base_speed_limit=m.data if m.data>=0 else None
  elif name.endswith('cmd_vel'):k.last_published_base=when,(m.linear.x,m.angular.z)
def pose(ci):
 key=round(ci['base_stamp'],6);k2=round(ci['joint_stamp'],6)
 b=od.get(key);q=js.get(k2)
 if b is None or q is None:return None
 return np.array(b+q)

original_evaluate=k.evaluate
out=[]
for x in chosen:
 cd=x['data']['candidate_diagnostics'];ci=cd['capture_inputs'];de=cd['checked_inputs']
 now=clock[0]=ci['checked_at'];seq=int(ci['snapshot_header'][2]);s=scans[seq];state=pose(ci)
 closing=de['checked_at'];cs=pose(de);g=scans[int(de['snapshot_header'][2])]
 adopt(now)
 sg=a.final_gear_goal_at(now,state); goal=a.goal_pose[:2];phase,scale,_=a._phase(now)
 block=int(np.searchsorted([t[-1] for t in a.native.times],phase));times=a.native.times[block];curve=a.native.refs[block]
 remain=np.linalg.norm(np.diff(curve[max(0,np.searchsorted(times,phase)-1):,:2],axis=0),axis=1).sum()
 reach=k.H*k.dt*min(a.base_speed_limit,k.limits['vmax'])+a.resume_distance
 rec=x['data']['base_obstruction_search']; local=a.route_track_at(now,s,state)
 assert local is not None and local[0]==rec['track_id']
 hit=local[1];trials=[];final_args=[]
 def evaluate(*args,**kwargs):
  import inspect
  caller=inspect.currentframe().f_back.f_code.co_name
  rr=original_evaluate(*args,**kwargs)
  controls=args[1];trk=kwargs.get('tracking') or (args[6] if len(args)>6 else {})
  for i,(u,valid,path,gap,ext,stop) in enumerate(zip(controls,rr[1],rr[3],rr[2],k.last_external_gaps,k.last_external_stop_gaps)):
   cmd=u[0].copy();cmd[:2]=base_command(cmd,k.limits);cmd[0]=np.clip(cmd[0],-a.base_speed_limit,a.base_speed_limit)
   eligible=True;why='pass'
   try:
    obs=a.route_track_at(closing,g,cs)
    if obs is None or obs[0]!=local[0] or np.linalg.norm(np.asarray(obs[1])-hit)>2*g.header[11]:raise ValueError('hit_changed')
    fg=checked_first_step(k,cs,cmd,g,closing,base_hit=obs[1],forecast_timing={})
    if np.max(np.abs(fg[5:11]-cs[5:11])) >.03:raise ValueError('arm_lead')
   except ValueError as e:eligible=False;why=str(e)
   trials.append(dict(batch=caller,n=len(controls),i=i,whole_brake_valid=bool(valid),gap=float(ext),
      end_stop_gap=float(stop),goal_progress=float(np.linalg.norm(state[:2]-goal)-np.linalg.norm(path[-1,:2]-goal)),
      end_xy=path[-1,:2].round(4).tolist(),cmd=cmd[:2].round(5).tolist(),latest_lease_brake=why))
  return rr
 orig_final=k.final_gear_rejoin
 def final(*args,**kwargs):
  final_args.append(args)
  return orig_final(*args,**kwargs)
 orig_parallel=k.parallel_pass
 parallel_context=[]
 def parallel(*args):
  import inspect
  context=inspect.currentframe().f_back.f_locals
  parallel_context.append((args[0],args[1],args[2],args[3],args[4],args[5],context['center'], args[8],args[9],args[13],args[12],context['old_external'][-1],context['old_stop_gaps'][-1]))
  return orig_parallel(*args)
 k.parallel_pass=parallel
 k.final_gear_rejoin=final
 k.evaluate=evaluate
 res,inf=a.plan(state,None,None,replace(s,hold_obstacle_endpoint_in_preview=True),now)
 prod_count=len(trials)
 orig_final_invoked=bool(final_args)
 goal_probe=None
 if (final_args or parallel_context) and sg is None:
  # Geometry-only diagnostic with the existing final-gear template. The route
  # eligibility failure remains binding for production.
  aa=list((final_args or parallel_context)[-1]);aa[5]=dict(aa[5],final_gear_goal=goal)
  accepted=orig_final(*aa)
  goal_probe=accepted is not None
  aa0=aa[7][:,:2]-state[:2];delta=goal-state[:2];axis=delta/np.linalg.norm(delta);normal=np.array([-axis[1],axis[0]])
  side=aa[10];body=aa[6] if False else aa[7];bodylat=(body[:,:2]-state[:2])@normal;objlat=(aa[8]-state[:2])@normal
  ga=bodylat.min()
  candidates=dict(side=float(side),goal_gate_projected_m=float((state[:2]-curve[0,:2])@(goal-curve[0,:2])/np.linalg.norm(goal-curve[0,:2])),resume=a.resume_distance,
    heading_cos=float(a.native.gears[block]*np.array([np.cos(state[2]),np.sin(state[2])])@axis),
    projected_lateral_gap=float(np.min(bodylat-body[:,3])-max(objlat) if side>0 else min(objlat)-np.max(bodylat+body[:,3])),
    side_requirement=3*g.header[11],measured_path_start=curve[0,:2].tolist(),
    num_diagnostic_candidates=len(trials)-prod_count)
 row=dict(sim_time=now-1000,seq=seq,old=x['data']['selection'],new=inf.get('selection'),
   local_track=local[0],hit=hit,recorded_hit=rec['hit_xy'],measured=state[:5].tolist(),goal=goal.tolist(),
   native_end=curve[-1,:2].tolist(),phase=phase,scale=scale,gear=a.native.gears[block],limit=a.base_speed_limit,
   adapter_goal=sg.tolist() if sg is not None else None,measured_goal_distance=float(np.linalg.norm(state[:2]-goal)),
   native_remaining=float(remain),reach=float(reach),horizon_s=float(k.H*k.dt),native_final_gear=block==len(a.native.refs)-1,
   production_rows=prod_count,goal_gate_detail=candidates if goal_probe is not None else None,final_template_called=orig_final_invoked,diagnostic_extra_goal_accepted=goal_probe,
   trials=trials)
 out.append(row)
 k.final_gear_rejoin=orig_final;k.parallel_pass=orig_parallel;k.evaluate=original_evaluate
 print(row['sim_time'],row['old'],row['new'],'goal',row['adapter_goal'],'remain/reach',remain,reach,[(b['batch'],b['n'],b['i'],round(b['gap'],4),round(b['goal_progress'],4),b['latest_lease_brake']) for b in trials if b['whole_brake_valid']],flush=True)
Path('/tmp/nov28_repeat_end/result.json').write_text(json.dumps(out,indent=2,default=float))

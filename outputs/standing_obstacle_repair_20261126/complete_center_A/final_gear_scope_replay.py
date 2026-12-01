import json, sys,csv,time
from unittest.mock import patch
import numpy as np
from dataclasses import replace
from pathlib import Path
ws=Path('/home/h/remani_ws')
sys.path.insert(0,str(ws/'outputs/standing_obstacle_repair_20261126'))
from replay_stationary_margin import wire, Snapshot, PiperArmModel
from active_arm_mppi import WholeBodyMPPI,wrap
from native_reference_adapter import NativeReferenceAdapter
import rosbag
p=ws/'outputs/standing_obstacle_repair_20261126'/sys.argv[1]
s=dict((k,float(v)) for k,v in []); raw=json.loads((p/'runtime_vehicle_params.json').read_text()); cfg=raw['whole_body_mppi']
model=PiperArmModel.from_parameters(raw['remani_planner_node']);model.lower[5]=max(model.lower[5],-.35); model.upper[5]=min(model.upper[5],.35)
k=WholeBodyMPPI(model,cfg['base_limits'],(model.lower,model.upper,cfg['arm_velocity'],cfg['arm_acceleration']),cfg['postures'],horizon=cfg['horizon'],step=1./cfg['rate_hz'],random_samples=cfg['random_samples'],arm_position_servo=cfg['arm_position_servo'])
a=NativeReferenceAdapter(k,k); start=1002.555
events=[r for r in map(json.loads,(p/'control_events.jsonl').open()) if r['kind']=='mppi_full' and 'base_obstruction_search' in r['data'] and 'valid' in (r['data'].get('base_obstruction_search') or {}) and r['data'].get('native_phase') is not None]
events = [next(e for e in events if e['ros_time']>1088.)]
odom, joints, snaps, tra,progress={}, {}, {}, [], []
want={int(r['data']['candidate_diagnostics']['capture_inputs']['snapshot_header'][2]) for r in events};prev=None
with rosbag.Bag(str(p/'planning.bag')) as bag:
 for _,m,t in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
  if t.to_sec()>events[-1]['ros_time']+.1:break
  v=wire(m)
  if prev is None and not v[20]:continue
  prev=Snapshot.decode(v,prev)
  if int(v[2]) in want:snaps[int(v[2])]=prev
 for topic,m,t in bag.read_messages(['/sim/odom','/sim/urdf_joint_states','/planning/trajectory','/mm_controller_node/trajectory_progress']):
  if t.to_sec()>events[-1]['ros_time']+.1:break
  if topic.endswith('odom'):
   q=m.pose.pose.orientation;pos=m.pose.pose.position
   odom[round(m.header.stamp.to_sec(),6)]=[pos.x,pos.y,np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),m.twist.twist.linear.x,m.twist.twist.angular.z]
  elif topic.endswith('states'):joints[round(m.header.stamp.to_sec(),6)]=np.array(m.position[:6])
  elif topic.endswith('trajectory'):tra.append((t.to_sec(),m))
  else:progress.append((t.to_sec(),m.vector.x))
jtimes=np.array(sorted(joints)); qseq=np.array([joints[t] for t in jtimes]);qdot=np.gradient(qseq,jtimes,axis=0)
rows=[];changed=[]
for e in events:
 s=e['data'];d=s['candidate_diagnostics'];c=d['capture_inputs'];t=c['checked_at'];j=round(c['joint_stamp'],6)
 if j not in joints or round(c['base_stamp'],6) not in odom:continue
 x=np.r_[odom[round(c['base_stamp'],6)],joints[j],qdot[np.searchsorted(jtimes,j)]]
 if 'measured_state' in d:x=np.array(d['measured_state'])
 cap=s['base_safety_speed_limit']; src=next(st for at,st in reversed(progress) if at<=t);a.native.clear();a.arm_pieces=[]
 for at,m in tra:
  if m.action==1 and at<=t and abs(m.header.stamp.to_sec()-src)<1e-6:
   a.native.feed(m,at);a.arm_pieces.extend((piece.duration,np.asarray(piece.data).reshape((8,8),order='F')[2:]) for piece in m.trajectory)
 ph=s['native_phase']; block=int(np.searchsorted([tt[-1] for tt in a.native.times],ph));g=a.native.gears[block]
 r=a._base_samples(ph,s['native_time_scale'],x[2],block);geom=a._base_samples(ph,1.,x[2],block); arm=a._arm_samples(np.minimum(a.native.times[block][-1],ph+s['native_time_scale']*k.dt*np.arange(1,k.H+1)))
 snap=replace(snaps[int(c['snapshot_header'][2])],hold_obstacle_endpoint_in_preview=True);search=s['base_obstruction_search'];hit=np.array(search['hit_xy'])
 ctx=dict(gear=g,identity=src,base_samples=r,detour_geometry=geom,resume_distance=.05,yaw_hold_speed=.04,base_speed_limit=cap,base_obstruction=hit)
 if 'local_track_id' in search:ctx['local_track_id']=search['local_track_id']
 if s.get('observed_detour_track_id') and s.get('selected_family') in ('left','right'):ctx['observed_detour_side']=1 if s['selected_family']=='left' else -1

 sys.path.insert(0,str(ws/'src/mm_remani/scripts'))
 from dynamic_rviz_scene import box_gaps
 axis=geom[-1,:2]-geom[0,:2];axis/=np.linalg.norm(axis);normal=np.array([-axis[1],axis[0]])
 tree=snap.groups[0][1];body=k.spheres(x[None])[0];coord=(body[:,:2]-hit)@normal;target=(tree.data[:,:2]-hit)@normal; side=1 if np.min(coord-body[:,3])>target.max() else -1
 route=a.native.refs[block];actor=json.loads((p/'obstacle_appearance.json').read_text()); box=dict(center=[actor['placement']['fixed_world_x_m'],actor['placement']['stops_forever_at_y_m'],.78],size=actor['actor']['size'])
 report=dict(time=t,reference_stamp=src,phase=ph,base=x[:5].tolist(),frozen_ref=geom[0].tolist(),ref_three=geom[-1].tolist(),axis=axis.tolist(),phase_lag=float(np.linalg.norm(geom[0,:2]-x[:2])),side=side,
    actual_base_gap=float(min(box_gaps(body[:47],box))),actual_arm_gap=float(min(box_gaps(body[47:],box))),base_v_limit=cap,hit=hit.tolist(),person=box,
    route_span=route[[0,-1],:2].tolist(),route_nearest_person=float(np.min(np.linalg.norm(route[:,:2]-box['center'][:2],axis=1))),
    original_search=search,recorded_select=s['selection'])
 a.active=True;a.continue_observed_detour=True;a.base_speed_limit=cap
 a.goal_pose=np.array([3.,0.,0.]);a.progress=(t,ph,s['native_time_scale'])
 measured_goal=a.final_gear_goal_at(t,x)
 print('verified scope',measured_goal,'reach',cap*k.dt*k.H+a.resume_distance)
 if measured_goal is not None:ctx['final_gear_goal']=measured_goal
 k.previous=None;k._obstruction_side=None
 result,info=k.obstruction_arcs(x,r[:,:4],arm,snap,t,ctx);report['updated_selection']=info.get('selection');report['updated_profile']=info.get('base_obstruction_search',{}).get('profile')
 print('production final selection',report['updated_selection'],report['updated_profile'],str(info.get('base_obstruction_search'))[-435:])
 report['production_search']=info.get('base_obstruction_search');report['verified_goal']=None if measured_goal is None else measured_goal.tolist()
 # Original native time samples, unscaled same-gear projection, measured-to-goal
 # and a pure along-route profile on one identical fresh full-body map.
 goal=np.array([3.,0.]);out_dir=goal-x[:2];out_dir/=np.linalg.norm(out_dir)
 print('base',x[:5],'hit',hit,'goal',goal,'side',side,'gear',g,'phase',ph,'cap',cap,'route',geom[0],geom[-1])
 print('all native',[(gear,np.round(ref[[0,-1],:3],3).tolist()) for gear,ref in zip(a.native.gears,a.native.refs)])
 print('tgt center',np.mean(tree.data[:,:2],axis=0),'normal',normal)
 u0,_=k.proposals(x,r[:,:4],arm,[(1.,0.)],tracking=ctx,reference_arm_only=True)
 uc=[];names=[]
 uc.append(u0[0]);names.append('native_frozen')
 ctx2=dict(ctx,base_samples=geom);u1,_=k.proposals(x,geom[:,:4],arm,[(1.,0.)],tracking=ctx2,reference_arm_only=True);uc.append(u1[0]);names.append('native_unscaled')
 for tgt_name,tgt in [('goal',goal),('gear_end',a.native.refs[block][-1,:2]),('unscaled_3s',geom[-1,:2]),('along',x[:2]+axis),('live_heading',x[:2]+g*np.array([np.cos(x[2]),np.sin(x[2])]))]:
  for sc in [.25,.4,.7,1.]:
   for gg in ((1.,-1.) if tgt_name=='goal' else (g,)):
    u=u0[0].copy();z=x.copy()
    for ix in range(k.H):
     delta=tgt-z[:2];dist=np.linalg.norm(delta);yaw=np.arctan2(gg*delta[1],gg*delta[0])
     err=wrap(yaw-z[2]);u[ix,0]=gg*min(cap,abs(geom[ix+1,3]),.8*dist)*max(0.,np.cos(err))*sc;u[ix,1]=np.clip(2*err,-k.limits['wmax'],k.limits['wmax']);z=k.advance(z,u[ix])
    uc.append(u);names.append(tgt_name+str((sc,gg)))
 uc.append(u0[0]*0.);names.append('stop')
 _,valid,_,z=k.evaluate(x,np.array(uc),r[:,:4],arm,snap,t,ctx);ext=k.last_external_gaps.copy();endgap=k.last_external_stop_gaps.copy()
 clean=replace(snap,groups=[],track_ids=());k.evaluate(x,np.array(uc),r[:,:4],arm,clean,t,ctx);static=k.last_external_gaps.copy()
 strict=replace(snap,hold_obstacle_endpoint_in_preview=False)
 def phys(state):
  spheres=k.spheres(state);return min(min(box_gaps(body,box)) for body in spheres)
 rows=[]
 for i,n in enumerate(names):
  stop=k.position_lease_brake_states(x,uc[i][0],lease=.30) if k.arm_position_servo else k.lease_brake_states(x,uc[i],lease=.30)
  lease=min(strict.query(k.spheres(stop),t+k.collision_dt*np.arange(len(stop)))[0])
  row=dict(name=n,valid=bool(valid[i]),external_m=ext[i],fully_stopped_gap_m=endgap[i],static_m=static[i],lease_m=lease,actual_person_m=phys(z[i]),goal_advance_m=float(np.linalg.norm(x[:2]-goal)-np.linalg.norm(z[i,-1,:2]-goal)),endpoint=z[i,-1,:3].tolist(),cmd=uc[i][0,:2].tolist())
  rows.append(row)
  if valid[i] or not '(' in n: print(n, bool(valid[i]),round(ext[i],4),round(lease,3),round(row['goal_advance_m'],3),np.round(z[i,-1,:3],3))
 report['native_blocks']=[dict(gear=gear,poses=ref[[0,-1],:3].tolist()) for gear,ref in zip(a.native.gears,a.native.refs)]
 report['probes']=rows;report['base_now']=x[:5].tolist()
 (p/'final_gear_scope_replay.json').write_text(json.dumps(report,indent=2)+'\n')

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
events = [events[i] for i in sorted(set(np.linspace(0,len(events)-1,6,dtype=int)))]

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
 cap=s['base_safety_speed_limit'];cap=k.limits['vmax'] if cap is None else cap; src=next(st for at,st in reversed(progress) if at<=t);a.native.clear();a.arm_pieces=[]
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
 if len(snap.groups)!=1:continue
 tree=snap.groups[0][1];body=k.spheres(x[None])[0];coord=(body[:,:2]-hit)@normal;target=(tree.data[:,:2]-hit)@normal; side=1 if np.min(coord-body[:,3])>target.max() else -1
 route=a.native.refs[block];actor=json.loads((p/'obstacle_appearance.json').read_text()); box=actor['actor']
 report=dict(time=t,reference_stamp=src,phase=ph,base=x[:5].tolist(),frozen_ref=geom[0].tolist(),ref_three=geom[-1].tolist(),axis=axis.tolist(),phase_lag=float(np.linalg.norm(geom[0,:2]-x[:2])),side=side,
    actual_base_gap=float(min(box_gaps(body[:47],box))),actual_arm_gap=float(min(box_gaps(body[47:],box))),base_v_limit=cap,hit=hit.tolist(),person=box,
    route_span=route[[0,-1],:2].tolist(),route_nearest_person=float(np.min(np.linalg.norm(route[:,:2]-box['center'][:2],axis=1))),
    original_search=search,recorded_select=s.get('selection'))
 template,_=k.proposals(x,r[:,:4],arm,[(1.,0.)],tracking=ctx,reference_arm_only=True)
 # Record the exact original base/arm profiles, including the existing
 # parallel and outward-biased rollouts, from the production generator.
 with patch.object(k,'evaluate',wraps=k.evaluate) as evaluate:
  k._obstruction_side=None;k.previous=None
  k.obstruction_arcs(x,r[:,:4],arm,snap,t,ctx)
 generated=evaluate.call_args_list[0].args[1]
 if len(generated)!=10:continue
 controls=[];names=[]
 for index,name in [(7,'existing_parallel'),(8,'existing_outward')]:
  for scale in [.4,1.]:
   u=generated[index].copy();u[:,0]*=scale;controls.append(u);names.append(name+'_'+str(scale))
 # Preserve the measured current tangent wherever it carries us along this
 # gear. This probes another *geometric* relationship without a fixed turn.
 u=generated[7].copy();u[:,1]=0.;u[:,0]*=.4
 controls.append(u);names.append('measured_heading_slow')
 controls.append(template[0]*0.);names.append('stop')
 row=dict(t=t,state=x[:5].tolist(),hit=hit.tolist(),side=side,axis=axis.tolist(),edges=(target.min(),target.max()),obs_span=[float(np.min((tree.data[:,:2]-x[:2])@axis)),float(np.max((tree.data[:,:2]-x[:2])@axis))],body_span=[float(np.min((body[:,:2]-x[:2])@axis-body[:,3])),float(np.max((body[:,:2]-x[:2])@axis+body[:,3]))],samples=[])
 for name,u in zip(names,controls):
  class Field:
   def query(self,spheres,times):
    # Always use the full measured track, relative to its original hit only
    # for local coordinates. The nearest side of every physical robot sphere
    # must stay outside the entire person's observed lateral silhouette.
    self.lateral=side*((spheres[:,:,:2]-hit)@normal)-spheres[:,:,3]-np.max(side*target)
    # Record physical Euclidean robot-to-measured-surface and occupied AABB separately.
    self.physical=tree.query(spheres[:,:,:3].reshape(-1,3))[0].reshape(spheres.shape[:2])-spheres[:,:,3]
    return snap.query(spheres,times)
  f=Field();_,valid,_,z=k.evaluate(x,u[None],r[:,:4],arm,f,t,ctx);ext=k.last_external_gaps[0]
  term=k.last_external_stop_gaps[0];static=replace(snap,groups=[],track_ids=())
  k.evaluate(x,u[None],r[:,:4],arm,static,t,ctx);static_gap=k.last_external_gaps[0]
  lease=k.position_lease_brake_states(x,u[0],lease=.30) if k.arm_position_servo else k.lease_brake_states(x,u,lease=.30)
  strict=replace(snap,hold_obstacle_endpoint_in_preview=False);brake=min(strict.query(k.spheres(lease),t+k.collision_dt*np.arange(len(lease)))[0])
  row['samples'].append(dict(name=name,full=bool(valid[0]),gap=float(ext),stop_end=term,static=static_gap,brake=brake,lateral=float(f.lateral.min()),physical=float(f.physical.min()),forward=float((z[0,-1,:2]-x[:2])@axis)))
 rows.append(row)
 # values are written to the result file
(p/'existing_side_profile_geometry.json').write_text(json.dumps(rows,indent=2)+'\n')

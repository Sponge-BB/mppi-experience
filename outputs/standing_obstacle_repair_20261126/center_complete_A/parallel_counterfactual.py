"""Replay one frame at a time using the recorded static distance field, measured track history,
gear, cap, and native polynomial. Reproduce all eight original candidate validity flags and
external gaps. On the same observations evaluate the current selected command and four fixed
parallel-direction counterfactuals. Captured odometry and URDF joint position match source
stamps; angular joint velocities for nonfailure frames are estimated from adjacent published
joint positions. Recorded support never certifies a complete trajectory around the person.
parallel_counterfactual.json is the frozen pre-parallel result. This script writes the replay
of whichever deployed kernel is currently active to parallel_repair_replay.json.
"""
import json, sys,csv
import numpy as np
from dataclasses import replace
from pathlib import Path
ws=Path('/home/h/remani_ws')
sys.path.insert(0,str(ws/'outputs/standing_obstacle_repair_20261126'))
from replay_stationary_margin import wire, Snapshot, PiperArmModel
from active_arm_mppi import WholeBodyMPPI,wrap
from native_reference_adapter import NativeReferenceAdapter
import rosbag
p=ws/'outputs/standing_obstacle_repair_20261126/center_complete_A'
s=dict((k,float(v)) for k,v in []); raw=json.loads((p/'runtime_vehicle_params.json').read_text()); cfg=raw['whole_body_mppi']
model=PiperArmModel.from_parameters(raw['remani_planner_node']);model.lower[5]=max(model.lower[5],-.35); model.upper[5]=min(model.upper[5],.35)
k=WholeBodyMPPI(model,cfg['base_limits'],(model.lower,model.upper,cfg['arm_velocity'],cfg['arm_acceleration']),cfg['postures'],horizon=cfg['horizon'],step=1./cfg['rate_hz'],random_samples=cfg['random_samples'],arm_position_servo=cfg['arm_position_servo'])
a=NativeReferenceAdapter(k,k); start=1002.555
events=[r for r in map(json.loads,(p/'control_events.jsonl').open()) if r['kind']=='mppi_full' and 32<=r['ros_time']-start<=36.48 and 'mode' in r['data']]
odom, joints, snaps, tra,progress={}, {}, {}, [], []
want={int(r['data']['candidate_diagnostics']['capture_inputs']['snapshot_header'][2]) for r in events};prev=None
with rosbag.Bag(str(p/'planning.bag')) as bag:
 for _,m,t in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
  if t.to_sec()>start+37:break
  v=wire(m)
  if prev is None and not v[20]:continue
  prev=Snapshot.decode(v,prev)
  if int(v[2]) in want:snaps[int(v[2])]=prev
 for topic,m,t in bag.read_messages(['/sim/odom','/sim/urdf_joint_states','/planning/trajectory','/mm_controller_node/trajectory_progress']):
  if t.to_sec()>start+37:break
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
 if j not in joints:continue
 x=np.r_[odom[round(c['base_stamp'],6)],joints[j],qdot[np.searchsorted(jtimes,j)]]
 if 'measured_state' in d:x=np.array(d['measured_state'])
 cap=s['base_safety_speed_limit']; src=next(st for at,st in reversed(progress) if at<=t);a.native.clear();a.arm_pieces=[]
 for at,m in tra:
  if m.action==1 and at<=t and abs(m.header.stamp.to_sec()-src)<1e-6:
   a.native.feed(m,at);a.arm_pieces.extend((piece.duration,np.asarray(piece.data).reshape((8,8),order='F')[2:]) for piece in m.trajectory)
 ph=s['native_phase']; block=int(np.searchsorted([tt[-1] for tt in a.native.times],ph));g=a.native.gears[block]
 r=a._base_samples(ph,s['native_time_scale'],x[2],block);geom=a._base_samples(ph,1.,x[2],block); arm=a._arm_samples(np.minimum(a.native.times[block][-1],ph+s['native_time_scale']*k.dt*np.arange(1,k.H+1)))
 snap=replace(snaps[int(c['snapshot_header'][2])],hold_obstacle_endpoint_in_preview=True);search=s['base_obstruction_search'];hit=np.array(search['hit_xy'])
 ctx=dict(gear=g,identity=src,base_samples=r,detour_geometry=geom,resume_distance=.05,yaw_hold_speed=.04,base_speed_limit=cap,base_obstruction=hit,observed_detour_side=-1.)
 old=k.evaluate; diagnostics={}
 def audit(state, controls, *args, **kwargs):
  cs,v,gg,z=old(state,controls,*args,**kwargs);diagnostics.update(controls=controls,states=z,valid=v,ext=k.last_external_gaps.copy(),cost=cs);return cs,v,gg,z
 k.evaluate=audit
 orig,info=k.obstruction_arcs(x,r[:,:4],arm,snap,t,ctx)
 k.evaluate=old
 u=diagnostics['controls'];v=diagnostics['valid']; baseline=np.r_[np.arange(7),len(v)-1];err=np.max(np.abs(diagnostics['ext'][baseline]-np.asarray(search['external_gaps_m'])))
 if orig is not None:
  selected=next(i for i,ui in enumerate(u) if np.allclose(orig[0],ui))
 else:selected=None
 axis=geom[-1,:2]-geom[0,:2];axis/=np.linalg.norm(axis);normal=np.r_[-axis[1],axis[0]]
 # Cruise along the route at this offset (or with a slight outward bias).
 # Same arm samples and ROS cap. Full forward/lease E-stop checks untouched.
 extra=np.repeat(u[:1],4,axis=0);z=np.tile(x,(4,1))
 yawdir=np.arctan2(g*axis[1],g*axis[0])+np.array([0.,-.15,-.30,-.45])
 for h in range(k.H):
  yawerr=wrap(yawdir-z[:,2]);extra[:,h,0]=g*min(cap,abs(geom[h+1,3]))*np.maximum(0.,np.cos(yawerr));extra[:,h,1]=np.clip(2*yawerr,-k.limits['wmax'],k.limits['wmax']); z=k.advance(z,extra[:,h])
 cost,valid,gaps,preds=k.evaluate(x,extra,r[:,:4],arm,snap,t,tracking=ctx)
 end=preds[:,-1]; headings=g*np.c_[np.cos(end[:,2]),np.sin(end[:,2])];delta=hit-end[:,:2]
 extmiss=np.minimum(np.linalg.norm(delta-np.maximum(0.,np.sum(delta*headings,axis=1))[:,None]*headings,axis=1),np.linalg.norm(preds[:,:,:2]-hit,axis=2).min(axis=1))
 rows.append(dict(t=e['ros_time']-start,selected=selected,real_cmd=[s['base_v'],s['base_w']],horizon_gaps_err=err,same_valid=bool(np.all(v[baseline]==search['valid'])),new_profile=info.get('base_obstruction_search',{}).get('profile'),new_cmd=orig[0][0,:2].tolist() if orig is not None else None,predicted_selected_progress_m=float((diagnostics['states'][selected,-1,:2]-x[:2])@axis) if selected is not None else None,
                  registered_side_offset=abs(float((hit-x[:2])@normal)),cap=cap,parallel_valid=valid.tolist(),parallel_dx=((end[:,:2]-x[:2])@axis).tolist(),parallel_ext=k.last_external_gaps.tolist(),parallel_miss_filter=(extmiss>search['projected_miss_m'][0]+.02).tolist(),parallel_control=extra[:,0,:2].tolist(),projected_miss=extmiss.tolist(),nominal_miss=search['projected_miss_m'][0]))
print('rows',len(rows),'original masks',sum(q['same_valid'] for q in rows),'original gap err',max(q['horizon_gaps_err'] for q in rows));print('selected',[(round(q['t'],2),q['selected'],q['real_cmd'][1]) for q in rows]);print('before movement cutoff')
for q in (rows[0],rows[len(rows)//2],rows[-4],rows[-1]):print(q)
(p/'parallel_repair_replay.json').write_text(json.dumps(rows,indent=2))

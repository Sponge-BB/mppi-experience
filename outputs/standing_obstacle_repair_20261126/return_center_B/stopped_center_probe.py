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
 k.previous=None;k._obstruction_side=None
 _,info=k.obstruction_arcs(x,r[:,:4],arm,snap,t,ctx);report['updated_selection']=info.get('selection');report['updated_profile']=info.get('base_obstruction_search',{}).get('profile')
 ulist=[];descs=[]
 template,_=k.proposals(x,r[:,:4],arm,[(1.,0.)],tracking=ctx,reference_arm_only=True)
 for basis,heading in [('native',np.arctan2(axis[1],axis[0])),('robot',x[2]),('goal',np.arctan2(-x[1],3.-x[0]))]:
  for ang in [0.,.08,.12,.15,.2,.25,.30,.35,.4,.45,.5,.7,.9,1.1]:
   for scale in [.25,.4,.6,.8]:
    u=template[0].copy(); z=x.copy();target=heading+side*ang
    for step in range(k.H):
     err=wrap(target-z[2]);u[step,0]=scale*min(abs(geom[step+1,3]),cap)*max(0,np.cos(err));u[step,1]=np.clip(2.*err,-k.limits['wmax'],k.limits['wmax']);z=k.advance(z,u[step])
    ulist.append(u);descs.append((basis,ang,scale))
 # Compare two-stage maneuvers: a finite straight or reverse base move,
 # followed by a turn away. The lease is still checked on actual first input.
 for onset in [-.6,-.3,0.,.3,.6,1.,1.4]:
  for yaw_delta in [.10,.25,.45,.7,1.,1.35]:
   for scale in [.25,.5,.8]:
    u=template[0].copy(); z=x.copy(); target=x[2]+side*yaw_delta
    for step in range(k.H):
     early=step*k.dt < abs(onset); err=wrap((x[2] if early else target)-z[2])
     u[step,0]=(-.45 if early and onset<0 else scale)*min(cap,abs(geom[step+1,3]))*max(0.,np.cos(err))
     u[step,1]=np.clip(2.*err,-k.limits['wmax'],k.limits['wmax']);z=k.advance(z,u[step])
    ulist.append(u);descs.append(('two_stage_'+str(onset),yaw_delta,scale))
 ulist.append(np.zeros_like(template[0])); descs.append(('stop',0.,0.))
 _,allowed,_,pred=k.evaluate(x,np.array(ulist),r[:,:4],arm,snap,t,ctx);external=k.last_external_gaps.copy()
 endg=k.last_external_stop_gaps.copy();clean=replace(snap,groups=[],track_ids=());k.evaluate(x,np.array(ulist),r[:,:4],arm,clean,t,ctx);static=k.last_external_gaps.copy();strict=replace(snap,hold_obstacle_endpoint_in_preview=False)
 probes=[]
 for i,(basis,angle,scale) in enumerate(descs):
  lease=k.lease_brake_states(x,ulist[i],lease=.30);lease_gap=strict.query(k.spheres(lease),t+np.arange(len(lease))*k.collision_dt)[0]
  pos=pred[i,-1,:2]-x[:2];probes.append(dict(basis=basis,angle=angle,scale=scale,allowed=bool(allowed[i]),external=float(external[i]),terminal=float(endg[i]),static=float(static[i]),lease=float(min(lease_gap)),advance=float(pos@axis),lateral=float(pos@normal),endpoint=pred[i,-1,:2].tolist()))
 trace={}
 for n in [descs.index(('native',.35,.25)),descs.index(('native',.35,.4)),len(ulist)-1]:
  class Field:
   def query(self,sph,times):
    qv,sv=snap.query(sph,times); self.trace=(qv,times-t);return qv,sv
  f=Field(); k.evaluate(x,ulist[n][None],r[:,:4],arm,f,t,ctx)
  gaps,tms=f.trace; ix=int(np.argmin(gaps))
  trace[str(descs[n])]=dict(t_at_min_m=float(tms[ix]),min_m=float(gaps[ix]),terminal=float(gaps[-1]),duration=float(tms[-1]),
     sample_s_m=[[round(float(sec),3),float(gaps[int(np.argmin(abs(tms-sec)))])] for sec in [0.,.3,.6,.9,1.2,1.5,1.8,2.1,2.4,2.7,3.,tms[-1]]])
 report['traces']=trace;print(trace)
 report['probes']=probes; print({key:v for key,v in report.items() if key not in ['probes','original_search']}); print(sorted([r for r in probes if r['allowed'] and r['external']>=external[-1]+.01 and r['advance']>.05 and r['static']>=.20 and r['lease']>=.10],key=lambda r:-r['advance'])[:4])
 (p/'stopped_center_probe.json').write_text(json.dumps(report,indent=2)+'\n')

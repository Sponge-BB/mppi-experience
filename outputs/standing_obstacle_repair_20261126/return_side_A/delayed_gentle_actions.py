"""Replay delivered-then-withdrawn route using every original full-body stop-retry frame."""
from dataclasses import replace
from pathlib import Path
import sys,json
import rosbag,numpy as np
Q=Path(__file__).resolve().parent
sys.path.insert(0,str(Q.parent))
from replay_stationary_margin import wire,Snapshot,PiperArmModel
from active_arm_mppi import WholeBodyMPPI,wrap
from native_reference_adapter import NativeReferenceAdapter
params=json.loads((Q/'runtime_vehicle_params.json').read_text());cfg=params['whole_body_mppi'];model=PiperArmModel.from_parameters(params['remani_planner_node']);model.lower[5]=max(model.lower[5],-.35);model.upper[5]=min(model.upper[5],.35)
k=WholeBodyMPPI(model,cfg['base_limits'],(model.lower,model.upper,cfg['arm_velocity'],cfg['arm_acceleration']),cfg['postures'],horizon=cfg['horizon'],step=1./cfg['rate_hz'],random_samples=cfg['random_samples'],arm_position_servo=cfg['arm_position_servo'])
a=NativeReferenceAdapter(k,k,continue_observed_detour=True)
events=[e['data']['candidate_diagnostics'] for e in map(json.loads,(Q/'control_events.jsonl').open()) if e['kind']=='mppi_full' and 1025.10<e['ros_time']<1025.80 and e['data']['candidate_diagnostics'].get('measured_state')]
wanted={int(d['snapshot_header'][2]) for d in events}; prev=None; snaps={};raw=[];hints=[];limits=[]
with rosbag.Bag(str(Q/'planning.bag')) as b:
 for _,msg,t in b.read_messages(['/mppi/collision_snapshot'],raw=True):
  p=wire(msg)
  if t.to_sec()>1026.:break
  if prev is None and not p[20]:continue
  prev=Snapshot.decode(p,prev)
  if int(p[2]) in wanted:snaps[int(p[2])]=replace(prev,hold_obstacle_endpoint_in_preview=True)
 for topic,m,t in b.read_messages(['/planning/trajectory','/mm_controller_node/trajectory_progress','/planning/safety_speed_limit','/planning/mppi_base_obstruction']):
  if t.to_sec()>1026.:break
  if topic.endswith('trajectory') and m.action==1:a.native.feed(m,t.to_sec())
  elif topic.endswith('obstruction'):hints.append((t.to_sec(),m))
  elif topic.endswith('limit'):limits.append((t.to_sec(),m.data))
rows=[]
for d in events[-1:]:
 snap=snaps[int(d['snapshot_header'][2])];x=np.array(d['measured_state']);r=np.array(d['native_base_samples']);arm=np.array(d['native_arm_reference']);now=d['plan_time'];geom=a._base_samples(d['native_phase'],1.,x[2],d['native_gear_block'])
 g=d['native_gear']; cap=next(v for at,v in reversed(limits) if at<=now);local=a.route_track_at(now,snap,x,geom);axis=geom[-1,:2]-geom[0,:2];axis/=np.linalg.norm(axis)
 ctx=dict(gear=g,identity=d['reference_revision'],base_samples=r,detour_geometry=geom,resume_distance=d['native_base_resume_distance'],yaw_hold_speed=d['native_yaw_hold_speed'],base_speed_limit=cap)
 ctrl,_=k.proposals(x,r[:,:4],arm,[(1.,0.)],tracking=ctx,reference_arm_only=True);actions=[];labels=[]
 for early in [-.20,-.08,0.,.08,.20,.35]:
  for late in [0.,.08,.15,.25,.35,.5,.7]:
   for onset in [.4,.7,1.,1.3,1.6,1.9,2.2]:
    u=ctrl[0].copy();z=x.copy();scale=.4
    for i in range(k.H):
     ang=early if i*k.dt<onset else late
     yaw=np.arctan2(g*axis[1],g*axis[0])+ang
     err=wrap(yaw-z[2]);u[i,0]=g*scale*min(max(cap,0.),abs(geom[i+1,3]))*max(0.,np.cos(err));u[i,1]=np.clip(2*err,-k.limits['wmax'],k.limits['wmax']);z=k.advance(z,u[i])
    actions.append(u);labels.append(([early,late,onset],scale))
 actions.append(ctrl[0]*0.);labels.append(('stop',0.))
 _,valid,_,z=k.evaluate(x,np.array(actions),r[:,:4],arm,snap,now,ctx);ext=k.last_external_gaps.copy();term=k.last_external_stop_gaps.copy()
 assigned=None if local is None else list(local);groups=[dict(id=float(i),speed_mps=float(np.linalg.norm(v)),bounds_xy=[tree.mins[:2].tolist(),tree.maxes[:2].tolist()],stationary_age=float(snap.header[18]-snap.stationary_since[i][0]) if i in snap.stationary_since else None) for i,(v,tree) in zip(snap.track_ids,snap.groups)]
 if local is not None:ctx['local_route_track']=local
 k._obstruction_side=None;k.previous=None
 result,info=k.plan(x,r[:,:4],arm,snap,now,tracking=ctx);search=info.get('base_obstruction_search',{})
 row=dict(now=now,scan=snap.header[18],local=assigned,groups=groups,cap=cap,axis=axis.tolist(),native_starts=a.native.start,selected=info.get('selected_family',info.get('mode')),actual_obstruction=search,probe=[dict(direction=int(0) if ang=='stop' else ang,scale=scale,valid=bool(valid[i]),external=ext[i],terminal=term[i],advance=(z[i,-1,:2]-x[:2])@axis,lateral=(z[i,-1,:2]-x[:2])@np.array([-axis[1],axis[0]])) for i,(ang,scale) in enumerate(labels)])
 # Test the current association rule against the actual forward portion of
 # the same measured track. Keep the identical timing, radius and speed gates.
 from scipy.spatial import cKDTree
 forward_groups=[]; forward_ids=[]
 for ident,(vel,tree) in zip(snap.track_ids,snap.groups):
  points=tree.data[((tree.data[:,:2]-x[:2])@axis)>0.]
  if len(points):forward_groups.append((vel,cKDTree(points)));forward_ids.append(ident)
 alt=a.route_track_at(now,replace(snap,groups=forward_groups,track_ids=forward_ids),x,geom)
 if alt is not None:
  k._obstruction_side=None;k.previous=None;ctx['local_route_track']=alt
  rr,qi=k.plan(x,r[:,:4],arm,snap,now,tracking=ctx)
  ss=qi.get('base_obstruction_search') or {};row.update(forward_observation=alt,alternate=qi.get('selection',qi.get('mode')),alternate_evidence=ss,alternate_command=None if rr is None else rr[0][0,:2].tolist())
 rows.append(row);print(now,assigned,groups,'selected',row['selected'],'valid probes',sum(valid),'max gap',max(ext),'stop',ext[-1])
(Q/'delayed_gentle_actions.json').write_text(json.dumps(rows,indent=2)+'\n')

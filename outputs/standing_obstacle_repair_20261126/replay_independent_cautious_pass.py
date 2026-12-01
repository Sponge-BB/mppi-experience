import json, sys,csv,time,hashlib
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
events=events[::max(1,len(events)//20)]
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
 k._obstruction_side=None
 original_side=k._obstruction_side
 orig,info=k.obstruction_arcs(x,r[:,:4],arm,snap,t,ctx)
 fresh=info.get('base_obstruction_search',info) or {}
 row=dict(t=e['ros_time'],old=s.get('selection'),profile=fresh.get('profile'),
          selected=info.get('selection'),old_valid=search['valid'],new_original_valid=fresh.get('valid'),
          computed_vw=orig[0][0,:2].tolist() if orig is not None else None)
 for key in ('cautious_gap_m','static_gap_m','lease_gap_m','stop_gap_m','terminal_gap_m','stop_terminal_gap_m','pass_gap_comparison','cautious_yaw_bias_rad','side_profile','side_gap_m','parked_side_gap_m','advance_m','track_id'):
  if key in fresh:row[key]=fresh[key]
 if fresh.get('profile') == 'cautious_alongside':
  picked_side=k._obstruction_side
  samples={}
  for enabled in (False,True):
   durations=[]
   for repeat in range(4):
    k._plan_geometry_active=True
    k._plan_geometry_cache=None
    k._plan_velocity_parameters=None
    k._obstruction_side=original_side
    with patch.object(snap,'confirmed_single_stationary_track',return_value=enabled):
     tic=time.perf_counter()
     k.obstruction_arcs(x,r[:,:4],arm,snap,t,ctx)
     durations.append(1000.*(time.perf_counter()-tic))
   samples['with_cautious_ms' if enabled else 'without_cautious_ms']=float(np.median(durations))
  k._obstruction_side=picked_side;k._plan_geometry_active=False;k._plan_geometry_cache=None
  row['median_kernel_ms']=samples
 rows.append(row)
print(p.name,len(rows),[(k,sum(r['profile']==k for r in rows)) for k in ('alongside','cautious_alongside',None)])
(p/(sys.argv[2] if len(sys.argv)>2 else 'independent_gentler_pass_5eed226c.json')).write_text(json.dumps(dict(kernel_sha256=hashlib.sha256((ws/'src/mm_remani/scripts/mppi/active_arm_mppi.py').read_bytes()).hexdigest(),method='No persistent side or warm-start assumed between isolated frames. Source-stamped odometry and joint positions, adjacent joint samples for velocities on non-failure frames, original ROS native curve/limit, dense static ESDF, full track histories. Captured requested side is only imposed where the logged association identifies it. Isolated decisions, no actuator or ROS master.',rows=rows),indent=2)+'\n')

"""Reproduce slow planner audit. Run with the sourced ROS workspace and /usr/bin/python3."""
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import rosbag,json,math,re,collections
from datetime import timezone,timedelta
import yaml
import numpy as np
s=Path(__file__).resolve().parents[2]
d=defaultdict(list)
topics='/move_base_simple/goal /rosout /planning/trajectory /planning/safety_speed_limit /planning/dynamic_point_flow_state /planning/dynamic_point_flow_ttc /planning/finish /mm_controller_node/trajectory_progress /cmd_vel /my_car_vel /odom /planning/mppi_refresh_request /planning/mppi_base_obstruction /dynamic_obstacle_tracker/motion_qualified_track_count /dynamic_obstacle_tracker/confirmed_track_count'.split()
def yaw(q):return math.atan2(2*(q.w*q.z+q.x*q.y),1.-2*(q.z*q.z+q.y*q.y))
for p in sorted(s.glob('core*.bag')):
 with rosbag.Bag(str(p)) as b:
  for n,m,t in b.read_messages(topics=topics):
   time=t.to_sec()
   if n=='/rosout':
    if m.name not in ('/remani_planner_node','/mm_controller_node','/whole_body_mppi','/real_base_controller'):continue
    v=[m.name,m.msg,m.level,m.header.stamp.to_sec(),m.line]
   elif n=='/move_base_simple/goal':v=[m.pose.position.x,m.pose.position.y,yaw(m.pose.orientation),m.header.frame_id]
   elif n=='/planning/trajectory':
    path=[]
    for piece in m.trajectory:
     coeff=np.array(piece.data).reshape((piece.num_dim,piece.num_order+1),order='F')
     ts=np.linspace(0.,piece.duration,max(3,math.ceil(piece.duration/.025)+1))
     pp=np.array([np.polyval(c,ts) for c in coeff[:2]]).T
     path.extend(pp.tolist())
    v=[m.action,m.header.stamp.to_nsec(),m.trajectory_id,path]
   elif n=='/odom':v=[m.pose.pose.position.x,m.pose.pose.position.y,yaw(m.pose.pose.orientation),m.twist.twist.linear.x,m.twist.twist.linear.y,m.twist.twist.angular.z]
   elif n=='/cmd_vel' or n=='/my_car_vel':v=[m.linear.x,m.angular.z] if hasattr(m,'linear') else str(m)[:150]
   elif n=='/mm_controller_node/trajectory_progress':v=[m.vector.x,m.vector.y,m.vector.z]
   elif n=='/planning/mppi_base_obstruction':v=[m.point.x,m.point.y,m.point.z]
   else:v=m.data
   d[n].append((time,v))
zone=timezone(timedelta(hours=8))
def clock(t):return datetime.fromtimestamp(t,zone).strftime('%H:%M:%S.%f')[:-3]
def epoch(s):return datetime.fromisoformat('2026-11-26T'+s+'+08:00').timestamp()
def select(n,lo,hi):return [(t,a) for t,a in d[n] if lo<=t<hi]
def round_vector(a):return np.round(np.array(a),4).tolist()
def counts(a):return dict(collections.Counter(a))
goals=d['/move_base_simple/goal']
def window(lo,hi):
 q=select('/odom',lo,hi)
 v=np.array([a[:2] for _,a in q])
 wheel=np.array([a for _,a in select('/my_car_vel',lo,hi)])
 cmd=np.array([a for _,a in select('/cmd_vel',lo,hi)])
 prog=np.array([a for _,a in select('/mm_controller_node/trajectory_progress',lo,hi)])
 limits=[(t[0],t[1]) for t in d['/planning/safety_speed_limit'] if t[0]<=lo]
 lim=([(clock(lo),limits[-1][1])] if limits else [])+[(clock(t),a) for t,a in select('/planning/safety_speed_limit',lo,hi) if t>lo]
 motion={}
 for key,x in [('wheel',wheel),('command',cmd)]:
  motion[key]={'samples':len(x),'median_abs_linear_mps':float(np.median(abs(x[:,0]))) if len(x) else None,
               'maximum_abs_linear_mps':float(np.max(abs(x[:,0]))) if len(x) else None,
               'fraction_magnitude_below_0.02mps':round(float(np.mean(abs(x[:,0])<.02)),4) if len(x) else None}
 return {'start':clock(lo),'end':clock(hi),'duration_s':round(hi-lo,3),
           'odom_start_end_xy_m':[round_vector(v[0]),round_vector(v[-1])],'odom_net_displacement_m':round(float(np.linalg.norm(v[-1]-v[0])),4),
           'odom_world_xy_span_m':round_vector(np.ptp(v,axis=0)),'motion':motion,'controller_progress_samples':len(prog),
           'reference_phase_scale_zero_samples':int(np.sum(prog[:,2]==0)),'no_active_reference_samples':int(np.sum(prog[:,0]==0)),
           'latched_speed_limits':[{'time':k,'mps':x} for k,x in lim],
           'point_flow_state_message_counts':counts(a for _,a in select('/planning/dynamic_point_flow_state',lo,hi))}
def hit(t,msg):
 def vec(k):return np.fromstring(re.search(k+r'=\[([^\]]+)\]',msg)[1],sep=' ')
 def num(k):return float(re.search(k+r'=(\S+)',msg)[1])
 p=vec('actual_xy_q')[:2]; yaw=num('actual_yaw');f=np.array([np.cos(yaw),np.sin(yaw)])
 cell=vec('voxel_center')
 return {'time':clock(t),'scope':'latest raw map stop witness','collision_type':int(num('collision_type')),'base_sphere':int(num('base_sphere')),
         'actual_base_world_xy':round_vector(p),'actual_yaw':yaw,'cell_world_xyz':round_vector(cell),'cell_forward_left_from_actual_base_m':round_vector([(cell[:2]-p)@f,np.cross(f,cell[:2]-p)]),
         'future_travel_before_detected_overlap_m':num('path_distance'),'stop_threshold_m':num('stop_threshold'),
         'sample_clearance_threshold_m':num('threshold'),'sample_distance_m':num('distance'),'gear':int(num('gear')),
         'observation_sequence':int(num('obs')),'esdf_sequence':int(num('esdf'))}
log_terms=['[FSM][DynamicLatency]','[FSM][MPPIRefresh]','[DetourRejoin]','[MovingHandoff]',
           'Future dynamic collision','Rejecting late moving repair','No validated transient-stop recovery','Fresh perception, feedback',
           'Real base entered','stop before replanning','tracking-owned stop','Tracker recovered, but another','MPPI withdrew','Persistent frozen arm','local target found',
           'KinoAstar: start','not feasible at relative time','static or swept point-flow planning collision','live obstacle collision type','clock for update',
           'emergency TTC','Early collision warning','Disable arm hold for clearance','[Optimizer] Stop after',
           'Stop global planning retries','freeze reference progress','Base tracking recovered','pause base progress','trajectory. POLY_TRAJ --> STAY']
out={'time_basis':'ROS bag receive timestamps in Asia/Shanghai; log source stamps also included. Route geometry sampled at <=25ms from all complete multi-part polynomial messages, real launch. Local route lateral deviation measured from chord joining that route start/end (an absolute path shape, not clearance to people). Speed limit -1 releases its guard. No observer/operator timestamps in this run.',
     'goal_intervals':[]}
for i,(lo,g) in enumerate(goals):
 hi=goals[i+1][0] if i+1<len(goals) else d['/odom'][-1][0]+.00001
 by_stamp={};aborts=[]
 for t,(act,st,seg,path) in select('/planning/trajectory',lo,hi):
  if act!=1:aborts.append({'time':clock(t),'action':act});continue
  if seg==1:by_stamp[st]={'received':clock(t),'path':[],'segments':[]}
  by_stamp[st]['path'].extend(path);by_stamp[st]['segments'].append(seg)
 paths=[]
 for st,z in by_stamp.items():
  p=np.array(z.pop('path'));ch=p[-1]-p[0];length=np.linalg.norm(ch);lat=np.cross(ch/length,p-p[0]) if length>.000001 else np.linalg.norm(p-p[0],axis=1)
  paths.append(dict(z,route_stamp_ns=st,start_end_world_xy_m=[round_vector(p[0]),round_vector(p[-1])],arc_length_m=round(float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()),4),
                    chord_length_m=round(float(length),4),lateral_signed_extrema_m=round_vector([lat.min(),lat.max()])))
 logs=select('/rosout',lo,hi)
 out['goal_intervals'].append({'goal':i+1,'pose':g,'start':clock(lo),'end':clock(hi),'motion':window(lo,hi),'routes':paths,'withdrawals':aborts,
   'finish_times':[clock(t) for t,a in select('/planning/finish',lo,hi) if a],
   'raw_stops':[hit(t,a[1]) for t,a in logs if '[LiveCollisionStop]' in a[1]],
   'evidence':[{'time':clock(t),'source_stamp':clock(a[3]),'node':a[0],'source_line':a[4],'message':a[1]} for t,a in logs if any(k in a[1] for k in log_terms)]})
out['focus_windows']={k:window(epoch(l),epoch(h)) for k,l,h in [('goal2_old_reference_frozen','19:46:24.123000','19:46:34.890000'),
 ('goal5_fault_to_new_route','19:47:38.112000','19:47:48.814000'),('goal5_fault_to_release','19:47:38.112000','19:47:49.257000'),
 ('goals6_to8_repeated_guard','19:48:41.663000','19:49:07.228000')]}
cfg=yaml.safe_load((s/'meta/vehicle-feedback-params.yaml').read_text())['remani_planner_node']
out['planner_parameters']={group:{key:cfg[group].get(key) for key in keys} for group,keys in {
 'fsm':['dynamic_local_replan_enable','dynamic_replan_horizon','dynamic_replan_handoff_time','dynamic_astar_search_time','dynamic_astar_replan_wall_time','global_plan_dynamic_replan_hold_time','global_plan_dynamic_emergency_min_distance','global_plan_dynamic_emergency_max_distance','actual_base_emergency_margin','global_plan_max_wall_time','global_plan_trial_times'],
 'dynamic_point_flow':['active_mode','active_replan','fail_safe_on_unavailable','tracked_occupancy_recovery','max_prediction_time'],
 'search':['visualize_search','yaw_resolution']}.items()}
# Attach actual search waypoints to each distinct planning attempt using bag delivery times.
repair_window=[(t,m[1]) for t,m in d['/rosout'] if epoch('19:46:23.080000') < t < epoch('19:46:36.750000') and m[0]=='/remani_planner_node']
runs=[(t,int(re.search(r'attempt (\d+)',msg)[1])) for t,msg in repair_window if 'Run short-horizon A* dynamic repair from' in msg]
markers=[]
for p in sorted(s.glob('planning_*.bag')):
 with rosbag.Bag(str(p)) as b:
  for topic,m,stamp in b.read_messages(topics=['/remani_planner_node/init_waypoints','/remani_planner_node/optimal_waypoints']):
   t=stamp.to_sec()
   if not runs[0][0]<=t<epoch('19:46:36.750000') or m.action!=0 or len(m.points)<2:continue
   xy=np.array([(p.x,p.y) for p in m.points]);v=xy[-1]-xy[0]
   lateral=np.cross(v/np.linalg.norm(v),xy-xy[0])
   markers.append((t,dict(topic=topic,received=clock(t),world_waypoints_xy=round_vector(xy),
                      lateral_min_m=round(float(min(lateral)),4),lateral_max_m=round(float(max(lateral)),4))))
attempts=[]
for i,(lo,n) in enumerate(runs):
 hi=runs[i+1][0] if i+1<len(runs) else epoch('19:46:36.750000')
 msgs=[(t,msg) for t,msg in repair_window if lo<=t<hi]
 result=next((msg for t,msg in msgs if '[FSM][DynamicLatency]' in msg),None)
 marks=[dict(m,since_attempt_began_s=round(t-lo,3)) for t,m in markers if lo<=t<hi]
 attempts.append(dict(attempt=n,started=clock(lo),waypoints=marks,outcome_log=result,
  optimizer_budget_exhausted=any('Stop after 0.60 s' in msg for t,msg in msgs),
  late_handoff_message=next((msg for t,msg in msgs if 'Rejecting late moving repair' in msg),None),
  moving_handoff_message=next((msg for t,msg in msgs if '[MovingHandoff]' in msg),None)))
out['goal2_repair_attempts']=attempts
dest=Path(__file__).with_name('slow_planner_evidence.json')
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(dest)

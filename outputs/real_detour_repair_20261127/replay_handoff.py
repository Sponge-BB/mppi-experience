"""Check the new handoff on original fully delivered brake records, offline."""
import datetime as dt, json, sys, math
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import rosbag
import rospy

root=Path('/home/h/remani_ws/experiments/online_remani_validation/results/real_test_20261127-091736')
script_dir = Path(__file__).parent/'src/mm_remani/scripts'
sys.path.insert(0, str(script_dir if script_dir.is_dir() else Path('/home/h/remani_ws/src/mm_remani/scripts')))
from whole_body_mppi import ArmHoldEpisode, AvoidanceEpisode, ObstacleStopRetry, WholeBodyNode
def local(t):return dt.datetime.fromtimestamp(t).strftime('%H:%M:%S.%f')[:-3]
def t(s):return dt.datetime.strptime('2026-11-27T'+s+'+0800','%Y-%m-%dT%H:%M:%S.%f%z').timestamp()
raw=[]; goals=[]; references=[]
for f in sorted(root.glob('core_*.bag'),key=lambda path:int(path.stem.split('_')[-1])):
 with rosbag.Bag(str(f)) as b:
  for topic,m,stamp in b.read_messages(['/mppi/status','/move_base_simple/goal','/mm_controller_node/trajectory_progress']):
   ts=stamp.to_sec()
   if topic=='/mppi/status':
    j=json.loads(m.data);j['_t']=ts;raw.append(j)
   elif topic=='/move_base_simple/goal':
    goals.append((ts,m.header.stamp.to_sec() or ts))
   else:
    if not references or m.vector.x != references[-1][1]:
     references.append((ts,m.vector.x))

windows=[('09:26:28.50','09:26:29.126'),('09:26:40.74','09:26:41.511'),('09:27:29.44','09:27:30.207'),('09:27:52.90','09:27:53.657')]
windows=[(t(a),t(b)) for a,b in windows]
stops=[a for a in raw if a['state']=='braking_for_new_obstacle_scan' and any(lo<=a['_t']<=hi for lo,hi in windows)]
headers=set()
for a in stops:
 d=a['candidate_diagnostics']
 for field in ('capture_inputs','checked_inputs'):
  h=d[field]['snapshot_header']
  headers.add(int(h[2]))
ids={}
for f in sorted(root.glob('geometry*.bag')):
 with rosbag.Bag(str(f)) as b:
  if not b.get_message_count():continue
  for lo,hi in windows:
   lo-=.85;hi+=.2
   if not(b.get_end_time()>=lo and b.get_start_time()<=hi):continue
   for _,msg,stamp in b.read_messages(['/mppi/collision_snapshot'],start_time=rospy.Time.from_sec(lo),end_time=rospy.Time.from_sec(hi)):
    a=np.asarray(msg.data)
    if int(a[2]) not in headers: continue
    start=32+7*int(a[12]);end=start+7*int(a[13]);ids[int(a[2])]=tuple(int(x) for x in np.unique(a[start+6:end:7]))
assert not headers-set(ids), headers-set(ids)
summary=[]
for lo,hi in windows:
 held=[j for j in stops if lo<=j['_t']<=hi];rows=[];r=None
 for j in held:
  d=j['candidate_diagnostics']; ti=d['checked_inputs']['checked_at']; hh=d['checked_inputs']['snapshot_header'];h=d['capture_inputs']['snapshot_header']
  snap=NS(track_ids=ids[int(h[2])],header=h)
  node=WholeBodyNode.__new__(WholeBodyNode)
  node.snapshot=NS(track_ids=ids[int(hh[2])],header=hh)
  node.continue_observed_detour=True;node.safety_speed_limit=j['base_safety_speed_limit'];node.refresh_pub=Mock();node.refresh_pub.get_num_connections.return_value=1
  accepted_goal=next(stamp for ts,stamp in reversed(goals) if ts<j['_t'])
  active_ref=next(stamp for ts,stamp in reversed(references) if ts<j['_t'])
  node.reference=NS(pending=j.get('pending_start_stamp'),active=True,goal_stamp=accepted_goal,native=NS(start=active_ref))
  node.base_stamp=d['checked_inputs']['base_stamp'];node.joint_stamp=d['checked_inputs']['joint_stamp']; node.execute=True; node.refresh_episode=AvoidanceEpisode();node.arm_hold_episode=ArmHoldEpisode(.06)
  node.bounded_obstacle_stop_retry_s=.6
  # Use bag clock as a common origin for monotonic intervals. Only measured intervals matter.
  if r is None:r=ObstacleStopRetry(node.reference.goal_stamp,node.reference.native.start,hi, h[18],initial_deadline=hi)
  assert j['base_v']==0 and j['base_w']==0
  reported=node.request_checked_stop_handoff(r,snap,ti,j['_t'],j,{'reference_status':'native_reference_ready'},None)
  rows.append({'delivered_stop_at':local(j['_t']),'obstruction_track':(j.get('base_obstruction_search') or {}).get('track_id'),'ids_capture':snap.track_ids,'ids_checked':node.snapshot.track_ids,'refresh_emitted':bool(reported),'deadline':local(r.deadline)})
 summary.append({'original_exhaustion':local(hi),'checked_frames':len(held),'refresh_would_emit':sum(z['refresh_emitted'] for z in rows),'deadline_if_no_subsequent_success':local(r.deadline) if r else None,'additional_observation_seconds_before_original_failure':round(r.deadline-hi,3) if r else 0.,'rows':rows})
p=Path(__file__).with_name('handoff_events.json')
p.write_text(json.dumps({'method':'Only previously delivered, strictly brake-checked zero commands at their captured and latest snapshot sequence and track IDs were passed through request_checked_stop_handoff offline. The slow-layer subscriber and eligible active-goal state are represented locally. A published event is not an acknowledgment. Intervals compare defaults with the first recorded exhaustion; old vehicle trajectory is fixed and no later recovery pass is inferred.','results':summary},indent=2)+'\n')
print([(j['original_exhaustion'],j['refresh_would_emit'],j['additional_observation_seconds_before_original_failure']) for j in summary])

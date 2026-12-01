"""Index recorded obstacle decisions with motion feedback. Times are seconds after local noon."""
from pathlib import Path
from collections import defaultdict
import datetime,json,math,pickle
import numpy as np
import rosbag
import sensor_msgs.point_cloud2 as pc
ws=Path('/home/h/remani_ws')
bagdir=ws/'experiments/online_remani_validation/results/real_test_20261129-115953'
t0=datetime.datetime(2026,11,29,12,tzinfo=datetime.timezone(datetime.timedelta(hours=8))).timestamp()
topics=['/mppi/status','/cmd_vel','/odom','/my_car_vel','/dynamic_points','/move_base_simple/goal','/planning/trajectory','/planning/finish','/planning/safety_speed_limit','/planning/mppi_base_obstruction','/tracking_fault','/rosout','/planning/dynamic_point_flow_state','/planning/dynamic_point_flow_ttc','/dynamic_obstacle_tracker/motion_qualified_track_count','/dynamic_obstacle_tracker/input_age','/dynamic_obstacle_tracker/processing_ms','/mm_controller_node/trajectory_progress']
stream=defaultdict(list);printed=set()
for path in sorted(bagdir.glob('core_*.bag')):
 with rosbag.Bag(str(path)) as bag:
  for top,m,stamp in bag.read_messages(topics):
   t=stamp.to_sec()-t0
   if top not in printed:print(top,m._type,m.__slots__,[(k,getattr(m,k)) for k in m.__slots__ if k in {'fields','point_step'}]);printed.add(top)
   if top=='/mppi/status':val=json.loads(m.data)
   elif top=='/cmd_vel':val=(m.linear.x,m.angular.z)
   elif top=='/odom':
    q=m.pose.pose.orientation;yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.z**2+q.y**2)); val=(m.pose.pose.position.x,m.pose.pose.position.y,yaw,m.twist.twist.linear.x,m.twist.twist.angular.z,m.header.stamp.to_sec()-t0)
   elif top=='/my_car_vel':val=str(m)
   elif top=='/dynamic_points':
    data=np.array(list(pc.read_points(m,skip_nans=False)),float)
    val=(m.header.stamp.to_sec()-t0,m.header.frame_id,data)
   elif top=='/move_base_simple/goal':val=(m.pose.position.x,m.pose.position.y)
   elif top=='/planning/trajectory':val=(m.action,m.trajectory_id,m.header.stamp.to_sec()-t0)
   elif top=='/planning/mppi_base_obstruction':val=(m.point.x,m.point.y,m.point.z,m.header.frame_id,m.header.stamp.to_sec()-t0)
   elif top=='/mm_controller_node/trajectory_progress':val=(m.vector.x,m.vector.y,m.vector.z)
   elif top=='/rosout':val=(m.name,m.level,m.msg)
   else:val=m.data
   stream[top].append((t,val))
pickle.dump(dict(stream),open('/tmp/stop29.pkl','wb'),protocol=4)
print('topics', {t:len(x) for t,x in stream.items()})

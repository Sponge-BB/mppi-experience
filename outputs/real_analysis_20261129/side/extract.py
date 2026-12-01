"""Extract source-timed tracked surfaces, odometry and original planning decisions; no ROS master."""
from pathlib import Path
import math,pickle,sys
from collections import Counter
import json
import numpy as np
import rosbag
root=Path.cwd()
sys.path.insert(0,str(root/'src/mm_remani/scripts/mppi'))
from native_reference import reference_polynomial
bagdir=root/'experiments/online_remani_validation/results/real_test_20261129-115953'
tps=['/odom','/dynamic_points','/mppi/status','/planning/trajectory','/move_base_simple/goal','/planning/finish','/planning/safety_speed_limit','/cmd_vel','/mm_controller_node/trajectory_progress','/joint_states_single','/map_to_odom']
db={tp:[] for tp in tps}
for f in sorted(bagdir.glob('core_*.bag')):
 with rosbag.Bag(str(f)) as b:
  for tp,m,st in b.read_messages(tps):
   t=st.to_sec()
   if tp=='/odom':
    a=m.pose.pose.position;q=m.pose.pose.orientation;v=m.twist.twist
    x=[m.header.stamp.to_sec(),a.x,a.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),v.linear.x,v.angular.z]
   elif tp=='/cmd_vel':x=[m.linear.x,m.angular.z]
   elif tp.endswith('goal'):x=[m.header.stamp.to_sec(),m.pose.position.x,m.pose.position.y,m.header.frame_id]
   elif tp.endswith('finish') or tp.endswith('limit'):x=m.data
   elif tp.endswith('status'):x=json.loads(m.data)
   elif tp.endswith('progress'):x=[m.vector.x,m.vector.y,m.vector.z]
   elif tp.endswith('trajectory'):
    try:ref=reference_polynomial(m) if m.action==1 else None
    except Exception:ref=None
    x=[m.header.stamp.to_sec(),m.action,m.trajectory_id,m.singul,ref]
   elif tp.endswith('states_single'):
    if db[tp] and t-db[tp][-1][0]<.025:continue
    x=[m.header.stamp.to_sec(),m.position[:6]]
   elif tp=='/dynamic_points':
    fields=['x','y','z','vx','vy','vz','track_id'];ft={f.name:f for f in m.fields}
    dt=np.dtype(dict(names=fields,formats=[{7:'<f4',6:'<u4',5:'<i4',8:'<f8'}[ft[n].datatype] for n in fields],offsets=[ft[n].offset for n in fields],itemsize=m.point_step))
    pts=np.frombuffer(m.data,dt);ids=pts['track_id']
    x=[m.header.stamp.to_sec(),{int(k):np.column_stack([pts[n][ids==k] for n in fields[:-1]]) for k in np.unique(ids)}]
   else:x=str(m)[:720]
   db[tp].append((t,x))
pickle.dump(db,open('/tmp/side29.pkl','wb'),protocol=4)
print({k:len(v) for k,v in db.items()})

from pathlib import Path
import sys,os,time
import numpy as np
import rospy,tf2_ros
from sensor_msgs.msg import PointCloud2
from sensor_msgs import point_cloud2
from tf.transformations import quaternion_matrix
p=Path(sys.argv[1]).resolve()
d=p/'raw_scan_audit'
while not (p/'parameters.yaml').exists():time.sleep(.12)
while not (p/'control_events.jsonl').exists():time.sleep(.1)
rospy.init_node('read_only_lidar_audit',anonymous=True,disable_signals=True)
assert rospy.get_param('/dynamic_rviz_simulator/out')==str(p) and rospy.get_param('/use_sim_time')
tf=tf2_ros.Buffer(rospy.Duration(3)); lis=tf2_ros.TransformListener(tf)
d.mkdir(exist_ok=True)
bag=[]
def cb(m):
 if bag and (m.header.stamp.to_sec()-bag[-1][0])<.095:return
 if len(bag)>40: del bag[0]
 bag.append((m.header.stamp.to_sec(),m))
sub=rospy.Subscriber('/sim/cloud',PointCloud2,cb,queue_size=1,buff_size=16777216)
import json
while not (p/'obstacle_appearance.json').exists():time.sleep(.05)
t0=1000+json.load(open(p/'obstacle_appearance.json'))['t']
for lo,hi in ((-.4,2.8),(21,23),(45,47),(67,69)):
 while rospy.get_time()<t0+hi+.15:time.sleep(.1)
 for ts,m in list(bag):
  if not t0+lo<=ts<=t0+hi:continue
  try:x=tf.lookup_transform('world',m.header.frame_id,m.header.stamp,rospy.Duration(.03))
  except Exception:continue
  t=x.transform.translation;q=x.transform.rotation
  rot=quaternion_matrix([q.x,q.y,q.z,q.w])[:3,:3]
  pts=np.array(list(point_cloud2.read_points(m,field_names=('x','y','z'),skip_nans=True)),dtype=np.float32).reshape(-1,3)
  np.savez_compressed(d/('%.3f.npz'%ts),lidar=pts,rotation=rot,translation=[t.x,t.y,t.z],stamp=ts,frame=m.header.frame_id,world='world')
 print('saved',sum(1 for _ in d.glob('*.npz')),flush=True)

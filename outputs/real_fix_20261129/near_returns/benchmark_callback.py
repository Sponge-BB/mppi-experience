from pathlib import Path
import json,io,time,threading,sys
import numpy as np
import rosbag,rospy,yaml
from unittest.mock import patch
ws=Path.cwd(); out=ws/'outputs/real_fix_20261129/near_returns'
record=ws/'experiments/online_remani_validation/results/real_test_20261129-115953'
sys.path[:0]=[str(ws/'experiments/real_vehicle_analysis_20261125/outputs/p1_replay'),str(ws/'src/mm_remani/scripts/mppi')]
from replay_filters import load_source,load_feedback,at_scan
from active_arm_model import PiperArmModel
rel='src/mm_remani/scripts/velodyne_transformer.py'
base=load_source('nearbase',ws/'rollback/20261129-160729-before-real-obstacle-feedback/files'/rel)
new=load_source('nearnew',ws/rel)
params=yaml.safe_load((record/'meta/vehicle-live-parameters.yaml').read_text())
tf,times,qs=load_feedback(sorted(record.glob('core_*.bag')));model=PiperArmModel.from_parameters(params['remani_planner_node'])
class Sink:
 def __init__(self):self.last_bytes=0;self.width=0;self.n=0
 def publish(self,m):
  buf=io.BytesIO();m.serialize(buf);self.last_bytes=buf.tell();self.width=m.width;self.n+=1
 def get_num_connections(self):return 1
class Buffer:
 def lookup_transform(self,target,source,stamp,timeout):return tf.lookup_transform_core(target,source,stamp)
def make(lib,changed):
 n=lib.CloudTransformer.__new__(lib.CloudTransformer);n.filter_self=True;n.model=model;n.target_frame='livox_frame';n.front_mount_echo_frame='livox_frame';n.joint_lock=threading.Lock();n.q=qs[0];n.self_filter_padding=lib.self_filter_padding(model.fixed_spheres,[]);n.joint_feedback_max_age=.2;n.tf_buffer=Buffer();n.pub=Sink();n.mapping_pub=Sink() if changed else None
 n.joints_at_scan=lambda t,now:(at_scan(round(t*1e9),times,qs),t)
 if changed:
  n.mapping_sparse=False;n.near_returns=new.NearReturnEvidence();grid=params['remani_planner_node']['grid_map']
  n.mapping_resolution=grid['resolution'];n.mapping_size=np.array([grid['map_size_'+i] for i in 'xyz']);n.mapping_origin=np.r_[-n.mapping_size[:2]/2,grid['ground_height']];n.mapping_local_range=np.array([grid['local_update_range_'+i] for i in 'xyz']);n.mapping_max_ray_length=grid['max_ray_length']
 return n
nodes=[make(base,False),make(new,True)]; rec=[];nscan=0
for f in sorted(record.glob('geometry_*.bag')):
 with rosbag.Bag(str(f)) as bag:
  for _,m,_ in bag.read_messages(['/livox/lidar_no_ground']):
   i=nscan;nscan+=1
   if not any(k<=i<k+90 for k in (220,1460,2800,3270,3550)):continue
   t=m.header.stamp.to_sec();elapsed=[0,0]
   with patch('rospy.get_time', return_value=t+.035):
    for which in ([1,0] if i%2 else [0,1]):
     n=nodes[which];prev=n.pub.n;start=time.perf_counter();n.cloud_cb(m);elapsed[which]=(time.perf_counter()-start)*1e3
     assert n.pub.n==prev+1
   assert nodes[0].pub.width==nodes[1].pub.width and nodes[1].mapping_pub.n==nodes[1].pub.n
   if i==220: print('wire bytes original full point_step',nodes[0].pub.last_bytes,nodes[0].pub.width,flush=True)
   rec.append([*elapsed,nodes[0].pub.last_bytes,nodes[1].mapping_pub.last_bytes,nodes[0].pub.width,nodes[1].mapping_pub.width])
a=np.array(rec);stats=dict(scans=len(a),original_callback_ms=np.percentile(a[:,0],[50,95,99]).tolist(),new_callback_ms=np.percentile(a[:,1],[50,95,99]).tolist(),paired_diff_ms=np.percentile(a[:,1]-a[:,0],[50,95,99]).tolist(),mean_diff_ms=(a[:,1]-a[:,0]).mean(),mean_full_bytes=a[:,2].mean(),mean_mapping_bytes=a[:,3].mean(),mean_full_points=a[:,4].mean(),mean_mapping_points=a[:,5].mean(),notes="Dense real prediction parameters. Actual bag scans, joint angles, scan TF, original self-filter and ROS serialization to BytesIO. Alternating run order; 450 paired scans at five windows. Does not include socket transit/ROS scheduling or rosbag LZ4 cost.")
(out/'callback_benchmark.json').write_text(json.dumps(stats,indent=2)+'\n');print(stats,flush=True)

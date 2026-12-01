"""Show a recorded real-vehicle decision on a loopback ROS master. No actuator publishers."""
from dataclasses import replace
from pathlib import Path
import json
import os
import sys
import time

import numpy as np
import rosbag
import rospy
import yaml
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float64MultiArray
from tf2_msgs.msg import TFMessage

out = Path(__file__).resolve().parent
ws = out.parents[1]
sys.path.insert(0, str(out.parent/'realtime_detour_20261128'))
import replay_decisions as r
from prediction_visualization import decode_prediction
from whole_body_mppi import WholeBodyNode

if os.environ['ROS_MASTER_URI'] != 'http://127.0.0.1:12489':
    raise SystemExit('Requires isolated test master')
r.BAGS = ws/'experiments/online_remani_validation/results/real_test_20261129-115953'
cfg = yaml.safe_load((r.BAGS/'meta/vehicle-live-parameters.yaml').read_text())
rospy.init_node('recorded_visual_fixture')
rospy.set_param('/remani_planner_node', cfg['remani_planner_node'])
rospy.set_param('/robot_description', cfg['robot_description'])
rospy.set_param('/remani_rviz/real_predict_profile',(ws/'src/mm_remani/rviz/real_predict.rviz').read_text())
rospy.set_param('/mppi_prediction_visualizer/show_candidate_search',True)
rospy.set_param('/mppi_prediction_visualizer/show_on_planner_route',True)
rospy.set_param('/mppi_prediction_visualizer/show_obstacle_boxes',True)
p=cfg['whole_body_mppi']
model=r.PiperArmModel.from_parameters(cfg['remani_planner_node'],ws/'src/my_description/robot/mm.urdf',ws/'src/mm_remani/config/mppi_shoulder_wrist_proxy.json')
model.lower[5]=max(-.35,model.lower[5])
model.upper[5]=min(.35,model.upper[5])
kernel=r.WholeBodyMPPI(model,p['base_limits'],(model.lower,model.upper,p['arm_velocity'],p['arm_acceleration']),p['postures'],horizon=p['horizon'],step=1/p['rate_hz'],random_samples=p['random_samples'])
row=next(x for x in r.collect()[0] if r.clock(x[0])=='12:04:21.321')
t,status,reported,cap,_,msgs,phase,scale,last,limit=row
seq,state,now=cap
diag=status['candidate_diagnostics']
now=diag.get('plan_time',now)
state=np.asarray(diag.get('measured_state',state))
adapter=r.NativeReferenceAdapter(kernel,kernel,continue_observed_detour=True)
for m in msgs:
    adapter.native.feed(m,now)
    adapter.arm_pieces.extend((q.duration,np.asarray(q.data).reshape(8,8,order='F')[2:].copy()) for q in m.trajectory)
_,block,end=adapter._base_reference(phase,scale,state[2])
samples=np.asarray(diag.get('native_base_samples',adapter._base_samples(phase,scale,state[2],block)))
arm=np.asarray(diag.get('native_arm_reference',adapter._arm_samples(np.minimum(end,phase+scale*kernel.dt*np.arange(1,kernel.H+1)))))
ctx=dict(identity=(msgs[0].header.stamp.to_sec(),block),gear=adapter.native.gears[block],base_samples=samples,
         detour_geometry=adapter._base_samples(phase,1.,state[2],block),resume_distance=adapter.resume_distance,
         yaw_hold_speed=adapter.yaw_hold_speed,base_speed_limit=limit,base_obstruction=reported['hit_xy'],rolling_detour=True)
for key in ('local_track_id','clearance_track_id'):
    if key in reported: ctx[key]=reported[key]
field=None
for f in sorted(r.BAGS.glob('geometry_*.bag')):
    with rosbag.Bag(str(f)) as bag:
        for _,wire,_ in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
            try:
                field=r.Snapshot.decode(np.frombuffer(wire[1],'<f8',offset=12),field)
            except r.SnapshotCacheMiss:
                continue
            if int(field.header[2])==seq: break
    if field is not None and int(field.header[2])==seq:break
assert int(field.header[2])==seq
kernel.capture_rollouts=kernel.collect_search_batches=True
kernel.last_published_base=last
result,_=kernel.obstruction_arcs(state,samples[:,:4],arm,replace(field,hold_obstacle_endpoint_in_preview=True),now,ctx)
flags=kernel.visual_rollouts[1]
assert np.any(flags) and np.any(~flags)
tf_by_child={}
cloud=selected=None
for f in sorted(r.BAGS.glob('core_*.bag')):
    with rosbag.Bag(str(f)) as bag:
        for topic,msg,stamp in bag.read_messages(['/tf','/tf_static','/dynamic_points','/mppi/prediction_rollouts'],end_time=rospy.Time.from_sec(t+.025)):
            if topic in ('/tf','/tf_static'):
                for transform in msg.transforms: tf_by_child[transform.child_frame_id]=transform
            elif topic=='/dynamic_points' and msg.width:
                cloud=msg
            elif topic=='/mppi/prediction_rollouts' and len(decode_prediction(msg.data)['selected']):
                selected=msg
assert cloud is not None and abs(t-cloud.header.stamp.to_sec())<.35
wire=list(selected.data)
assert abs(t-wire[2])<.35
selected_pub=rospy.Publisher('/mppi/prediction_rollouts',Float64MultiArray,queue_size=1)
node=WholeBodyNode.__new__(WholeBodyNode)
node.search_pub=rospy.Publisher('/mppi/search_rollouts',Float64MultiArray,queue_size=1)
cloud_pub=rospy.Publisher('/dynamic_points',PointCloud2,queue_size=1)
tf_pub=rospy.Publisher('/tf_static',TFMessage,queue_size=1,latch=True)
tf_pub.publish(TFMessage(transforms=list(tf_by_child.values())))
print('READY',len(flags),int(sum(flags)),cloud.width,len(tf_by_child),flush=True)
while not rospy.is_shutdown():
    wall=rospy.get_time()
    cloud.header.stamp=rospy.Time.from_sec(wall)
    cloud_pub.publish(cloud)
    wire[2]=wall
    selected_pub.publish(Float64MultiArray(data=wire))
    node.publish_search(kernel,wall)
    time.sleep(.18)

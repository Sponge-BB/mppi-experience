"""Independent full-body probes at the end of the completed short detour; no commands sent."""
import json
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import rosbag
from scipy.spatial.transform import Rotation
WS=Path('/home/h/remani_ws')
RUN=WS/'outputs/standing_obstacle_repair_20261126/handoff_center_2'
sys.path.insert(0,str(RUN.parent))
from replay_stationary_margin import wire,Snapshot,PiperArmModel
from active_arm_mppi import WholeBodyMPPI,wrap
sys.path.insert(0,str(WS/'src/mm_remani/scripts'))
from dynamic_rviz_scene import box_gaps
params=json.loads((RUN/'runtime_vehicle_params.json').read_text());cfg=params['whole_body_mppi']
model=PiperArmModel.from_parameters(params['remani_planner_node'])
model.lower[5]=max(model.lower[5],-.35);model.upper[5]=min(model.upper[5],.35)
k=WholeBodyMPPI(model,cfg['base_limits'],(model.lower,model.upper,cfg['arm_velocity'],cfg['arm_acceleration']),cfg['postures'],horizon=cfg['horizon'],step=1./cfg['rate_hz'],random_samples=cfg['random_samples'],arm_position_servo=cfg['arm_position_servo'])
want=[1060.0,1063.0,1070.0];frames={};joints=odom=None
previous=None
last_joint=None; dq=np.zeros(6)
with rosbag.Bag(str(RUN/'planning.bag')) as bag:
 for topic,m,t in bag.read_messages(['/mppi/collision_snapshot','/sim/odom','/sim/urdf_joint_states']):
  if t.to_sec()>max(want)+.3: break
  if topic.endswith('odom'):
   q=m.pose.pose.orientation;yaw=Rotation.from_quat([q.x,q.y,q.z,q.w]).as_euler('xyz')[2]
   odom=np.array([m.pose.pose.position.x,m.pose.pose.position.y,yaw,m.twist.twist.linear.x,m.twist.twist.angular.z])
  elif topic.endswith('states'):
   joints=np.asarray(m.position[:6]);stamp=m.header.stamp.to_sec()
   if last_joint is not None and stamp>last_joint[0]:dq=(joints-last_joint[1])/(stamp-last_joint[0])
   last_joint=(stamp,joints)
  else:
   data=m.data
   if previous is None and not data[20]:continue
   previous=Snapshot.decode(data,previous)
   stamp=next((w for w in want if w not in frames and t.to_sec()>=w),None)
   if stamp:
    frames[stamp]=(t.to_sec(),np.r_[odom,joints,dq],replace(previous,hold_obstacle_endpoint_in_preview=True))
obs=json.loads((RUN/'obstacle_appearance.json').read_text())
print(obs)

actor = obs['actor'].copy()
actor['center']=[actor['center'][0], obs['placement']['stops_forever_at_y_m'], actor['center'][2]]
result = []
for sec,(now,measured,snap) in frames.items():
    anchor = measured[:2]
    goal=np.array([3.,0.])
    axis = goal-anchor
    axis/=np.linalg.norm(axis)
    expected_yaw=np.arctan2(axis[1],axis[0])
    for stage,station,yaw0,speed,yaw_target in [
            ('current_first_pivot',0.,measured[2],0.,expected_yaw),
            ('pivot_second_half',0.,.75,0.,expected_yaw),
            ('north_start',0.,expected_yaw,.10,expected_yaw),
            ('north_middle',.42,expected_yaw,.10,expected_yaw),
            ('north_arrive',.78,expected_yaw,.08,expected_yaw),
            ('at_goal_pivot_home',float(np.linalg.norm(goal-anchor)),expected_yaw,0.,0.),
            ('at_goal_final_pivot',float(np.linalg.norm(goal-anchor)),.75,0.,0.)]:
        state=measured.copy()
        state[:2] = anchor + station*axis
        state[2] = yaw0
        if stage != 'current_first_pivot':state[3:5] = 0.
        controls=np.zeros((1,k.H,8));z=state.copy()
        for index in range(k.H):
            controls[0,index,0]=speed; controls[0,index,1]=np.clip(wrap(yaw_target-z[2]),-.25,.25)
            z=k.advance(z,controls[0,index])
        ref=np.tile(np.r_[state[:3],0.],(k.H+1,1))
        _,ok,minimum,poses=k.evaluate(state,controls,ref,state[5:11],snap,now)
        external=float(k.last_external_gaps[0]);first=controls[0,0]
        stop=k.position_lease_brake_states(state,first,lease=.30) if k.arm_position_servo else k.lease_brake_states(state,first[None],lease=.30)
        brake=np.min(replace(snap,hold_obstacle_endpoint_in_preview=False).query(k.spheres(stop),now+k.collision_dt*np.arange(len(stop)))[0])
        body=k.spheres(poses[0])
        wall=float(np.min(np.minimum(4.-abs(body[:,:,0]),3.-abs(body[:,:,1]))-body[:,:,3]))
        person=float(min(np.min(box_gaps(spheres,actor)) for spheres in body))
        row=dict(scan=float(snap.header[18]),stage=stage,source_pose=state[:3].tolist(),all_safe=bool(ok[0]),external_m=external,strict_lease_brake_m=float(brake),wall_physical_m=wall,person_physical_m=person,xyz_yaw_after=poses[0,-1,:3].tolist())
        print(row)
        result.append(row)
Path('/tmp/handoff_center2_reconnect_probe.json').write_text(json.dumps(result,indent=2)+'\n')

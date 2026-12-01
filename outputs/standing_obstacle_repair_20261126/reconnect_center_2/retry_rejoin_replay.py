"""Check recovery at every new recorded scan before the actual reference cancellation."""
from pathlib import Path
import json,sys
from dataclasses import replace
import numpy as np
import rosbag
Q=Path(__file__).resolve().parent
sys.path.insert(0,str(Q.parent))
from replay_stationary_margin import wire,Snapshot,PiperArmModel
from active_arm_mppi import WholeBodyMPPI
from native_reference_adapter import NativeReferenceAdapter

params=json.loads((Q/'runtime_vehicle_params.json').read_text())
cfg=params['whole_body_mppi']
model=PiperArmModel.from_parameters(params['remani_planner_node'])
model.lower[5]=max(model.lower[5],-.35);model.upper[5]=min(model.upper[5],.35)
k=WholeBodyMPPI(model,cfg['base_limits'],(model.lower,model.upper,cfg['arm_velocity'],cfg['arm_acceleration']),cfg['postures'],horizon=cfg['horizon'],step=1./cfg['rate_hz'],random_samples=cfg['random_samples'],arm_position_servo=cfg['arm_position_servo'])
a=NativeReferenceAdapter(k,k,continue_observed_detour=True)
status=[e for e in map(json.loads,(Q/'control_events.jsonl').open()) if e['kind']=='mppi_full']
sample=next(e['data']['candidate_diagnostics'] for e in status if e['data'].get('mode')=='obstacle_retry_brake' and 1062.49<e['ros_time']<1063.)
sources=[e for e in status if e['data'].get('mode')=='whole_body_fallback' and e['data'].get('base_v',0)>0
         and (e['data'].get('base_obstruction_search') or {}).get('profile') in ('alongside','cautious_alongside')]
state_odom=[];joints=[];progress=[];tra=[];caps=[];fields=[];prev=None;last=None
with rosbag.Bag(str(Q/'planning.bag')) as b:
    for topic,m,t in b.read_messages(['/sim/odom','/sim/urdf_joint_states','/planning/trajectory','/mm_controller_node/trajectory_progress','/planning/safety_speed_limit']):
        if t.to_sec()>1064.7:break
        if topic.endswith('odom'):
            q=m.pose.pose.orientation;p=m.pose.pose.position
            state_odom.append((t.to_sec(),np.array([p.x,p.y,np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),m.twist.twist.linear.x,m.twist.twist.angular.z])))
        elif topic.endswith('states'):
            tsource=m.header.stamp.to_sec();q=np.asarray(m.position[:6]);dq=np.zeros(6) if not joints or tsource<=joints[-1][1] else (q-joints[-1][2][:6])/(tsource-joints[-1][1])
            joints.append((t.to_sec(),tsource,np.r_[q,dq]))
        elif topic.endswith('trajectory'):tra.append((t.to_sec(),m))
        elif topic.endswith('progress'):progress.append((t.to_sec(),m))
        else:caps.append((t.to_sec(),m.data))
    src=next(m.vector.x for t,m in reversed(progress) if t<=1062.49)
    for t,m in tra:
        if m.action==1 and abs(m.header.stamp.to_sec()-src)<1e-6:
            a.native.feed(m,t)
            a.arm_pieces.extend((piece.duration,np.asarray(piece.data).reshape((8,8),order='F')[2:]) for piece in m.trajectory)
    entry=next(e for e in sources if e['ros_time']>=src and e['data']['selected_family']=='left')
    for _,m,t in b.read_messages(['/mppi/collision_snapshot'],raw=True):
        if t.to_sec()>1064.6:break
        h=wire(m)
        if prev is None and not h[20]:continue
        prev=Snapshot.decode(h,prev)
        if h[18]>=1062.18 and last!=h[18]:fields.append((t.to_sec(),replace(prev,hold_obstacle_endpoint_in_preview=True)))
        last=h[18]
        if t.to_sec()<=entry['ros_time']:entry_map=prev

def pose(t):
    return np.r_[next(p for at,p in reversed(state_odom) if at<=t),next(p for at,_,p in reversed(joints) if at<=t)]
def phase(t):
    m=next(m for at,m in reversed(progress) if at<=t and abs(m.vector.x-src)<1e-6)
    a.progress=(m.header.stamp.to_sec(),m.vector.y,m.vector.z)
a.active=True;a.goal_pose=np.array([3.,0.,0.]);a.goal_stamp=1002.
a.revision=sample['reference_revision']
phase(entry['ros_time'])
a.mark_detour_delivered(entry['ros_time'],entry_map,pose(entry['ros_time']),'left',1)
assert a.delivered_pass is not None
rows=[]
for t,snap in fields:
    phase(t);x=pose(t);p,scale,error=a._phase(t)
    if error:continue
    block=int(np.searchsorted([z[-1] for z in a.native.times],p))
    a.base_speed_limit=next(cap for at,cap in reversed(caps) if at<=t)
    if a.base_speed_limit<0:a.base_speed_limit=None
    r=a._base_samples(p,scale,x[2],block); geom=a._base_samples(p,1.,x[2],block)
    arm=a._arm_samples(np.minimum(a.native.times[block][-1],p+scale*k.dt*np.arange(1,k.H+1)))
    ctx=dict(identity=src,gear=a.native.gears[block],base_samples=r,detour_geometry=geom,base_speed_limit=a.base_speed_limit,resume_distance=a.resume_distance,yaw_hold_speed=a.yaw_hold_speed)
    guide=a.pass_guidance_at(t,snap,x)
    if guide is not None:ctx['pass_guidance']=guide
    local=a.route_track_at(t,snap,x,geom)
    if local is not None:ctx['local_route_track']=local
    k.previous=None;k._obstruction_side=None
    result,info=k.plan(x,r[:,:4],arm,snap,t,tracking=ctx)
    cmd=result[0][0] if result is not None else None
    brake=None
    if cmd is not None:
        trajectory=(k.position_lease_brake_states(x,cmd,lease=.30) if k.arm_position_servo else k.lease_brake_states(x,cmd[None],lease=.30))
        brake=float(min(replace(snap,hold_obstacle_endpoint_in_preview=False).query(k.spheres(trajectory),t+k.collision_dt*np.arange(len(trajectory)))[0]))
    row=dict(scan=float(snap.header[18]),received=t,snapshot=int(snap.header[2]),id=list(snap.track_ids),stable=snap.confirmed_single_stationary_track(1),speed=float(np.linalg.norm(snap.groups[0][0])),phase=p,cap=a.base_speed_limit,measured_pose=x[:5].tolist(),guidance=guide,selection=info.get('selection',info.get('mode')),command=None if cmd is None else cmd[:2].tolist(),lease_brake_gap_m=brake)
    print(round(row['scan'],3),round(t,3),row['stable'],row['selection'],row['command'],brake);rows.append(row)
(Q/'retry_rejoin_replay.json').write_text(json.dumps(dict(method='Earliest bag receipt of each unique scan, most recent received base/joint feedback, recorded native curve/progress/limit and first actually delivered left alongside, no ROS publication. Under the still-accepted route before the logged slow abort.',source_stamp=src,entry=entry['ros_time'],rows=rows),indent=2)+'\n')

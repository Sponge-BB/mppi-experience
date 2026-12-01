"""Probe the failed parent's real simulation capture/delivery pairs; no ROS publishers."""
import csv, json, math, sys
from pathlib import Path
from collections import Counter
from dataclasses import replace
import numpy as np
import rosbag

ws=Path.cwd()
out=Path(__file__).resolve().parent
case=ws/'outputs/mppi_arc_cruise_20261130/delivery_center'
sys.path[:0]=[str(ws/'src/mm_remani/scripts/mppi'),str(ws/'src/mm_remani/scripts')]
from active_arm_model import PiperArmModel
from active_arm_mppi import WholeBodyMPPI, Snapshot
from native_reference_adapter import NativeReferenceAdapter
from whole_body_mppi import checked_first_step,base_command

params=json.loads((case/'runtime_vehicle_params.json').read_text())
params={k.lstrip('/'):v for k,v in params.items()}
cfg=params['whole_body_mppi']
model=PiperArmModel.from_parameters(params['remani_planner_node'])
model.lower[5]=max(model.lower[5],-.35)
model.upper[5]=min(model.upper[5],.35)
kernel=WholeBodyMPPI(model,cfg['base_limits'],(model.lower,model.upper,cfg['arm_velocity'],cfg['arm_acceleration']),cfg['postures'],horizon=cfg['horizon'],step=1/cfg['rate_hz'],random_samples=cfg['random_samples'])
kernel.arm_position_servo=cfg.get('arm_position_servo',True)
adapter=NativeReferenceAdapter(kernel,kernel,continue_observed_detour=True)
records=[]
for l in (case/'control_events.jsonl').open():
    e=json.loads(l)
    if e['kind']=='mppi_full' and 1043 <= e['ros_time'] <= 1064:
        records.append((e['ros_time'],e['data']))
samples=[];last=0.
for t,d in records:
    if d.get('state')!='command_delivered' or t<1049.9 or t-last<.7 or d.get('selection'):continue
    samples.append((t,d));last=t
wanted={int(d['candidate_diagnostics'][key]['snapshot_header'][2]) for t,d in samples for key in ('capture_inputs','checked_inputs')}
track={};stationary={};snaps={};curves={};positions={};arms={};obs=None
with rosbag.Bag(str(case/'planning.bag')) as bag:
    for topic,m,t in bag.read_messages(['/sim/odom','/sim/urdf_joint_states','/planning/trajectory','/mppi/collision_snapshot']):
        if t.to_sec()>1064.4:break
        if topic=='/mppi/collision_snapshot':
            a=np.asarray(m.data)
            if obs is None and not a[20]:continue
            obs=Snapshot.decode(a,obs)
            seq=int(a[2]);track[seq]=list(obs.track_ids)
            stationary[seq]=obs.confirmed_single_stationary_track(1)
            if seq in wanted:snaps[seq]=obs
        elif topic=='/planning/trajectory' and m.action==1:
            adapter.native.feed(m,t.to_sec())
            adapter.arm_pieces.extend((p.duration,np.asarray(p.data).reshape(8,8,order='F')[2:]) for p in m.trajectory)
        elif t.to_sec()>1048 and topic=='/sim/odom':
            q=m.pose.pose.orientation;x=m.pose.pose.position
            positions[round(m.header.stamp.to_sec(),6)]=[x.x,x.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),m.twist.twist.linear.x,m.twist.twist.angular.z]
        elif t.to_sec()>1048 and topic=='/sim/urdf_joint_states':
            arms[round(m.header.stamp.to_sec(),6)]=list(m.position[:6])+list(m.velocity[:6])
truth=list(csv.DictReader((case/'state.csv').open()))
time_axis=np.array([1000+json.loads((case/'result.json').read_text())['start_time_s']+float(r['t']) for r in truth])
dq=np.array([[float(r['dq%d'%j]) for j in range(1,7)] for r in truth])
def feedback(c):
    joint=arms[round(c['joint_stamp'],6)]
    vel=[np.interp(c['joint_stamp'],time_axis,v) for v in dq.T]
    return np.array(positions[round(c['base_stamp'],6)]+joint[:6]+vel)
witness=[]
for t,d in records:
    c=d['candidate_diagnostics']['capture_inputs']
    seq=int(c['snapshot_header'][2])
    if 1049<t<1055:
        g=d.get('pass_guidance') or {}
        a=d.get('base_obstruction_search') or {}
        final=d['candidate_diagnostics'].get('checked_inputs',c)
        checked=int(final['snapshot_header'][2])
        witness.append(dict(t=t,stationary_at_delivery=stationary.get(checked),state=d['state'],selection=d.get('selection',d.get('mode')),stage=g.get('stage'),memo_track=g.get('track_id'),alongside_track=a.get('track_id'),profile=a.get('profile'),observed_tracks=track.get(seq)))
rows=[]
for t,d in samples:
    c=d['candidate_diagnostics']['capture_inputs'];l=d['candidate_diagnostics']['checked_inputs']
    s=feedback(c);now=c['checked_at'];phase=d['native_phase'];scale=d['native_time_scale']
    _,block,end=adapter._base_reference(phase,scale,s[2])
    base=adapter._base_samples(phase,scale,s[2],block);arm=adapter._arm_samples(np.minimum(end,phase+scale*kernel.dt*np.arange(1,kernel.H+1)))
    targets=adapter.forward_capture_targets(s,block,phase,scale,base[0])
    if targets is None:continue
    ctx=dict(identity=(d['source_stamp'],block),gear=adapter.native.gears[block],base_samples=base,resume_distance=adapter.resume_distance,yaw_hold_speed=adapter.yaw_hold_speed,base_speed_limit=d.get('base_safety_speed_limit'),forward_capture_targets=targets)
    path=adapter.native.refs[block];heading=path[np.isfinite(path[:,2]),2]
    if len(heading):ctx['forward_capture_endpoint']=(*path[-1,:2],heading[-1])
    snap=replace(snaps[int(c['snapshot_header'][2])],hold_obstacle_endpoint_in_preview=True)
    adapter.active=True
    adapter.progress=(now,phase,scale)
    local=adapter.route_track_at(now,snap,s)
    prev=next(((pt,(prev['base_v'],prev['base_w'])) for pt,prev in reversed(records) if pt<now and prev.get('base_v') is not None),None)
    kernel.last_published_base=prev
    result,info=kernel.plan(s,base[:,:4],arm,snap,now,ctx)
    status='blocked';v=w=None
    if result is not None:
        cmd=result[0][0].copy();cmd[:2]=base_command(cmd,kernel.limits);v,w=cmd[:2]
        try:
            checked_first_step(kernel,feedback(l),cmd,snaps[int(l['snapshot_header'][2])],l['checked_at'])
            status='pass'
        except ValueError as exc:status=str(exc)
    rows.append(dict(ros_time=t,local_hit=local,xy=s[:2].tolist(),yaw_deg=float(np.rad2deg(s[2])),sample=base[0,:2].tolist(),rear_bearing_deg=float(np.rad2deg(np.arctan2(base[0,1]-s[1],base[0,0]-s[0]))),parent=[d.get('mode'),d['base_v'],d['base_w']],targets=[xy.tolist() for xy in targets],selected=info.get('selection'),v=v,w=w,strict_lease=status))
(out/'center_fixed.json').write_text(json.dumps(dict(note='Generic fallback branch isolated. Same parent simulation feedback, polynomial, scan and phase; joint velocities interpolated from state.csv; no private pass memo or callback times inferred.',rows=rows,observations=witness),indent=2))
for r in witness:
    if r['t']>1049.7:print(round(r['t'],2),r['selection'],r['stage'],r['memo_track'],r['profile'],r['observed_tracks'])
print(len(rows),Counter((r['selected'],r['strict_lease']) for r in rows))

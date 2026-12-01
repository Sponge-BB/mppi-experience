"""Recompute standing-person candidate decisions on captured real maps and native trajectories."""
from dataclasses import replace
from datetime import datetime
import hashlib
import sys
import json
from pathlib import Path
import numpy as np
import rosbag
import yaml
from replay_stationary_margin import OUT, RUN, Snapshot, PiperArmModel, wire
from active_arm_mppi import WholeBodyMPPI
from native_reference import NativeReference
from native_reference_adapter import NativeReferenceAdapter

params = yaml.safe_load((RUN/'meta/vehicle-feedback-params.yaml').read_text())
cfg = params['whole_body_mppi']
model = PiperArmModel.from_parameters(params['remani_planner_node'])
model.lower[5], model.upper[5] = max(-.35,model.lower[5]), min(.35,model.upper[5])
def kernel():
    return WholeBodyMPPI(model,cfg['base_limits'],
        (model.lower,model.upper,cfg['arm_velocity'],cfg['arm_acceleration']),cfg['postures'],
        horizon=cfg['horizon'],step=1./cfg['rate_hz'],random_samples=cfg['random_samples'],
        arm_position_servo=cfg.get('arm_position_servo',False))

seqs = {r['seq'] for r in json.loads((RUN/'meta/analysis/fast_clearance_replay.json').read_text())['rows']}
observations, decisions, trajectories, limits, hints = {}, {}, [], [], []
base, joints, progresses, freezes, goals = {}, {}, [], {}, []
for f in sorted(RUN.glob('core_*.bag')):
    with rosbag.Bag(str(f)) as bag:
        for topic, m, ts in bag.read_messages(['/mppi/status','/planning/trajectory','/planning/safety_speed_limit','/planning/mppi_base_obstruction','/odom','/joint_states_single','/mm_controller_node/trajectory_progress','/move_base_simple/goal']):
            t = ts.to_sec()
            if topic == '/mppi/status':
                status = json.loads(m.data)
                d = status.get('candidate_diagnostics',{})
                if ('structured_labels' in d and d.get('snapshot_header')
                        and int(d['snapshot_header'][2]) in seqs):
                    decisions[int(d['snapshot_header'][2])] = (t,d)
                clock=datetime.fromtimestamp(t).strftime('%H:%M:%S')
                capture=d.get('capture_inputs',{})
                if ('19:46:25' <= clock <= '19:46:34' and clock not in freezes
                        and status.get('native_time_scale')==0 and 'snapshot_header' in capture):
                    freezes[clock]=(t,status,capture)
            elif topic=='/move_base_simple/goal':
                goals.append((t,m))
            elif topic=='/odom':
                q=m.pose.pose.orientation
                pos=m.pose.pose.position
                base[round(m.header.stamp.to_sec(),6)]=[pos.x,pos.y,np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),m.twist.twist.linear.x,m.twist.twist.angular.z]
            elif topic=='/joint_states_single':
                ii=[m.name.index('joint'+str(i)) for i in range(1,7)]
                joints[round(m.header.stamp.to_sec(),6)]=list(np.array(m.position)[ii])+list(np.array(m.velocity)[ii])
            elif topic.endswith('trajectory_progress'):
                progresses.append((t,m.vector.x))
            elif topic.endswith('trajectory') and m.action == 1:
                trajectories.append((t,m))
            elif topic.endswith('limit'):
                limits.append((t,m.data))
            elif topic.endswith('obstruction'):
                hints.append((t,m))

for t,status,c in freezes.values():
    state = base[round(c['base_stamp'],6)]+joints[round(c['joint_stamp'],6)]
    stamp=c['checked_at']
    start=next(v for at,v in reversed(progresses) if at<=stamp)
    k=kernel()
    adapter=NativeReferenceAdapter(k,k)
    for at,m in trajectories:
        if at<=stamp and abs(m.header.stamp.to_sec()-start)<1.e-6:
            adapter.native.feed(m,at)
            adapter.arm_pieces.extend((p.duration,np.asarray(p.data).reshape((8,8),order='F')[2:].copy()) for p in m.trajectory)
    phase=status['native_phase']
    block=int(np.searchsorted([tt[-1] for tt in adapter.native.times],phase))
    r=adapter._base_samples(phase,0.,state[2],block)
    arm=adapter._arm_samples(np.full(k.H,phase))
    d=dict(measured_state=state,native_base_samples=r,native_arm_reference=arm,reference_revision=start,
        native_base_resume_distance=adapter.resume_distance,native_yaw_hold_speed=adapter.yaw_hold_speed,
        native_gear=adapter.native.gears[block],native_gear_block=block,native_phase=phase,native_time_scale=0.,
        snapshot_header=c['snapshot_header'],plan_time=stamp,feasible=status['feasible'],source='exact_source_stamps_and_frozen_curve')
    seq=int(c['snapshot_header'][2])
    decisions[seq]=(t,d)
    seqs.add(seq)
times=[t for t,_ in decisions.values()]
previous = None
for f in sorted(RUN.glob('geometry_*.bag')):
    with rosbag.Bag(str(f)) as bag:
        if not bag.get_message_count() or bag.get_end_time() < min(times)-4 or bag.get_start_time() > max(times)+1:
            continue
        for _,m,ts in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
            if ts.to_sec()>max(times)+1:break
            values=wire(m)
            if previous is None and not values[20]:continue
            previous=Snapshot.decode(values,previous)
            if int(values[2]) in seqs:
                observations[int(values[2])]=previous
assert set(observations)==seqs==set(decisions)
rows=[]
for seq,(t,d) in sorted(decisions.items()):
    k=kernel()
    adapter=NativeReferenceAdapter(k,k,continue_observed_detour=True)
    state,ref,arm=map(np.asarray,(d['measured_state'],d['native_base_samples'],d['native_arm_reference']))
    plan_time=d['plan_time']
    matches={}
    for at,m in trajectories:
        start=m.header.stamp.to_sec()
        if at<=plan_time and start<=plan_time:
            native=matches.setdefault(start,NativeReference())
            native.feed(m,at)
    for start in sorted(matches,reverse=True):
        adapter.native=matches[start]
        if len(adapter.native.refs)<=d['native_gear_block']:continue
        trial=adapter._base_samples(d['native_phase'],d['native_time_scale'],state[2],d['native_gear_block'])
        if np.allclose(trial,ref,atol=2e-5):
            break
    else:raise ValueError(('no equivalent native curve',seq))
    fields=replace(observations[seq],hold_obstacle_endpoint_in_preview=True)
    geom=adapter._base_samples(d['native_phase'],1.,state[2],d['native_gear_block'])
    cap=next((v for at,v in reversed(limits) if at<=plan_time),None)
    cap=cap if cap is not None and cap>=0 else None
    ctx=dict(gear=d['native_gear'],identity=d['reference_revision'],base_samples=ref,
        resume_distance=d['native_base_resume_distance'],yaw_hold_speed=d['native_yaw_hold_speed'],
        base_speed_limit=cap,detour_geometry=geom)
    goal=next((m for at,m in reversed(goals) if at<=plan_time),None)
    if goal is not None:
        adapter.active=True
        adapter.goal_pose=np.array([goal.pose.position.x,goal.pose.position.y,0.])
        adapter.progress=(plan_time,d['native_phase'],d['native_time_scale'])
        adapter.base_speed_limit=cap
        final_goal=adapter.final_gear_goal_at(plan_time,state)
        if final_goal is not None:
            ctx['final_gear_goal']=final_goal
    hit=next((m for at,m in reversed(hints) if at<=plan_time and
        abs(abs(m.point.z)-start)<1e-6 and -.005<=plan_time-m.header.stamp.to_sec()<=.4),None)
    local=adapter.route_track_at(plan_time,fields,state,geom)
    if hit is not None and hit.point.z>0:
        ctx['base_obstruction']=(hit.point.x,hit.point.y)
    elif local is not None:ctx['local_route_track']=local
    result, info=k.plan(state,ref[:,:4],arm,fields,plan_time,tracking=ctx)
    search=info.get('base_obstruction_search',{})
    rows.append(dict(time=datetime.fromtimestamp(t).isoformat(timespec='milliseconds'),
        snapshot=seq, originally_valid=d['feasible'], new_valid=info.get('feasible'),
        selected=info.get('selected_family',info.get('mode')),
        command_vw=result[0][0,:2].tolist() if result is not None else None,
        predicted_base_displacement_m=float(np.linalg.norm(result[1][-1,:2]-state[:2])) if result is not None else None,
        max_forward_command_mps=float(np.max(np.abs(result[0][:,0]))) if result is not None else None,
        source=d.get('source','recorded_measured_state_and_timed_samples'),
        route_track=local, direct=ctx.get('base_obstruction'), speed_cap=cap,
        final_goal_eligible='final_gear_goal' in ctx, candidates_valid=search.get('valid'), projected_miss_m=search.get('projected_miss_m'),
        external_gaps_m=search.get('external_gaps_m')))
(OUT/(sys.argv[1] if len(sys.argv)>1 else 'real_detour_replay.json')).write_text(json.dumps(dict(adapter_sha256=hashlib.sha256((OUT.parents[1]/'src/mm_remani/scripts/mppi/native_reference_adapter.py').read_bytes()).hexdigest(),kernel_sha256=hashlib.sha256((OUT.parents[1]/'src/mm_remani/scripts/mppi/active_arm_mppi.py').read_bytes()).hexdigest(),method='Fresh kernel for each deterministic replay, reference reconstructed from and checked against the recorded native polynomial and exact time samples. Last recorded speed cap and matched slow hint are used. Real map, track histories, arm/base state and braking. These are isolated candidate decisions, not published commands or a closed-loop trajectory.', rows=rows),indent=2)+'\n')
for row in rows: print(row['time'],row['originally_valid'],row['selected'],row['new_valid'],row['command_vw'])

"""Recompute standing-person candidate decisions on captured real maps and native trajectories."""
from dataclasses import replace
import resource
from datetime import datetime
import json
from pathlib import Path
import numpy as np
import rosbag
import yaml
from replay_stationary_margin import OUT, RUN, Snapshot, PiperArmModel, wire
from active_arm_mppi import WholeBodyMPPI
from native_reference import NativeReference
from native_reference_adapter import NativeReferenceAdapter

from replay_final_real_frames import hashes, checked_first_step
from whole_body_mppi import base_command

runtime_hashes = hashes()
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
base, joints, progresses, freezes = {}, {}, [], {}
for f in sorted(RUN.glob('core_*.bag')):
    with rosbag.Bag(str(f)) as bag:
        for topic, m, ts in bag.read_messages(['/mppi/status','/planning/trajectory','/planning/safety_speed_limit','/planning/mppi_base_obstruction','/odom','/joint_states_single','/mm_controller_node/trajectory_progress']):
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
    hit=next((m for at,m in reversed(hints) if at<=plan_time and
        abs(abs(m.point.z)-start)<1e-6 and -.005<=plan_time-m.header.stamp.to_sec()<=.4),None)
    local=adapter.route_track_at(plan_time,fields,state,geom)
    if hit is not None and hit.point.z>0:
        ctx['base_obstruction']=(hit.point.x,hit.point.y)
        adapter.active = True
        adapter.progress = (plan_time,d['native_phase'],d['native_time_scale'])
        adapter.base_obstruction = (start,hit.header.stamp.to_sec(),ctx['base_obstruction'])
        target = adapter.clearance_track_at(plan_time,fields,state)
        if target is not None:
            ctx['clearance_track_id'] = target
    elif local is not None:ctx['local_route_track']=local
    result, info=k.plan(state,ref[:,:4],arm,fields,plan_time,tracking=ctx)
    search=info.get('base_obstruction_search',{})
    command = None
    prefix_result = None
    if result is not None:
        command = result[0][0].copy()
        command[:2] = base_command(command,k.limits)
        if cap is not None:
            if cap <= .001:
                command[:2] = 0.
            else:
                command[0] = np.clip(command[0],-cap,cap)
        h = None
        if search:
            if search.get('local_track_id') is not None and local is not None:
                h=local[1]
            else:
                h=ctx.get('base_obstruction')
        strict = observations[seq]
        opts = {'forecast_timing': {}} if strict.groups else {}
        try:
            if search.get('profile') == 'cautious_alongside':
                if not strict.confirmed_single_stationary_track(search['track_id']):
                    raise ValueError('no_stationary_evidence_before_prefix_check')
                opts['minimum_external_gap'] = (3. if search.get('pass_gap_comparison')=='passing_bottleneck' else 2.)*strict.header[11]
            first = checked_first_step(k,state,command,strict,plan_time,h,**opts)
            if np.max(np.abs(first[5:11]-state[5:11])) > .03:
                raise ValueError('arm_target_exceeds_current_feedback_lead')
            prefix_result='pass'
        except ValueError as err:
            prefix_result=str(err)
    rows.append(dict(time=datetime.fromtimestamp(t).isoformat(timespec='milliseconds'),
        snapshot=seq, observed_track_speeds_mps=[float(np.linalg.norm(v)) for v,_ in fields.groups],
        observed_stationary_s=[float(fields.header[18]-fields.stationary_since[key][0]) if key in fields.stationary_since else None for key in fields.track_ids],
        after_speed_clip_vw=command[:2].tolist() if command is not None else None,
        strict_lease_brake_at_source=prefix_result, profile=search.get('profile'), originally_valid=d['feasible'], new_valid=info.get('feasible'),
        selected=info.get('selected_family',info.get('mode')),
        command_vw=result[0][0,:2].tolist() if result is not None else None,
        predicted_base_displacement_m=float(np.linalg.norm(result[1][-1,:2]-state[:2])) if result is not None else None,
        max_forward_command_mps=float(np.max(np.abs(result[0][:,0]))) if result is not None else None,
        source=d.get('source','recorded_measured_state_and_timed_samples'),
        route_track=local, direct=ctx.get('base_obstruction'), speed_cap=cap,
        candidates_valid=search.get('valid'), projected_miss_m=search.get('projected_miss_m'),
        external_gaps_m=search.get('external_gaps_m')))
assert runtime_hashes == hashes()
sha = runtime_hashes['src/mm_remani/scripts/mppi/active_arm_mppi.py'][:12]
dest=OUT/('final_real_detours_'+sha+'.json')
if dest.exists():
    raise FileExistsError(dest)
dest.write_text(json.dumps(dict(method='Each decision starts independently with the recorded base/arm and matched original current native polynomial/time samples. Uses the last received speed limit and fresh matching obstruction. Local observed obstacles can nominate an arc. First command enforced coupled saturation and captured limit. Source-time collision geometry, watchdog hold and braking use the captured map. This does not recreate closed-loop motion, deadlines, future observations, or a previous simulated decision. Frozen reference frames recover phase, velocity and both state stamps from the original records.', runtime_sha256=runtime_hashes, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024., rows=rows),indent=2)+'\n')
for row in rows: print(row['time'],row['originally_valid'],row['selected'],row['new_valid'],row['command_vw'])

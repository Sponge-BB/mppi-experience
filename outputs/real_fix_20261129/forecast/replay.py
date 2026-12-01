"""Replay recorded candidates, feedback, latest command guards and the early advisory offline."""
import argparse
from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import sys
import time

import numpy as np
import rosbag
import yaml

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
BAGS = ROOT/'experiments/online_remani_validation/results/real_test_20261129-115953'
parser = argparse.ArgumentParser()
parser.add_argument('--release', help='Use kernel from this incremental release or its parents')
parser.add_argument('--output', type=Path, default=OUT/'real_replay.json')
args=parser.parse_args()
def release_file(relative):
    if not args.release:
        return ROOT/relative
    parents={cols[0]:cols[1] for cols in (row.split('\t') for row in
             (ROOT/'rollback/VERSIONS.tsv').read_text().splitlines()) if len(cols)>=2}
    version=args.release
    while version:
        candidate=ROOT/'rollback'/version/'files'/relative
        if candidate.exists():
            return candidate
        version=parents[version]
    raise ValueError('Missing file in release ancestry: '+relative)

def load_module(name,relative):
    source=release_file(relative)
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    spec=importlib.util.spec_from_file_location(name,str(source))
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return digest

sys.path.insert(0,str(ROOT/'src/mm_remani/scripts/mppi'))
kernel_sha=load_module('active_arm_mppi','src/mm_remani/scripts/mppi/active_arm_mppi.py')
adapter_sha=load_module('native_reference_adapter','src/mm_remani/scripts/mppi/native_reference_adapter.py')
sys.path.insert(0,str(ROOT/'outputs/realtime_detour_20261128'))
import replay_decisions as r

r.BAGS=BAGS
cfg=yaml.safe_load((BAGS/'meta/vehicle-live-parameters.yaml').read_text())
par=cfg['whole_body_mppi']
model=r.PiperArmModel.from_parameters(cfg['remani_planner_node'],ROOT/'src/my_description/robot/mm.urdf',
                                     ROOT/'src/mm_remani/config/mppi_shoulder_wrist_proxy.json')
model.lower[5]=max(-.35,model.lower[5])
model.upper[5]=min(.35,model.upper[5])
def kernel():
    return r.WholeBodyMPPI(model,par['base_limits'],(model.lower,model.upper,par['arm_velocity'],par['arm_acceleration']),
                            par['postures'],horizon=par['horizon'],step=1/par['rate_hz'],random_samples=par['random_samples'])

def early_inputs():
    statuses,odometry,progress,plans=[],{},[],defaultdict(list)
    for path in sorted(BAGS.glob('core_*.bag')):
        with rosbag.Bag(str(path)) as bag:
            for topic,msg,stamp in bag.read_messages(['/odom','/mppi/status','/planning/trajectory',
                                                      '/mm_controller_node/trajectory_progress']):
                if topic=='/odom':
                    pose,twist=msg.pose.pose,msg.twist.twist
                    q=pose.orientation
                    yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
                    odometry[round(msg.header.stamp.to_sec(),6)]=np.array([pose.position.x,pose.position.y,
                                                                          yaw,twist.linear.x,twist.angular.z])
                elif topic=='/mppi/status':
                    payload=json.loads(msg.data)
                    cap=payload.get('candidate_diagnostics',{}).get('capture_inputs') or {}
                    if (cap.get('snapshot_header') and cap.get('base_stamp') is not None
                            and payload.get('reference_source')=='native_polynomial' and payload.get('native_phase') is not None):
                        statuses.append((stamp.to_sec(),int(cap['snapshot_header'][2]),cap['checked_at'],
                            round(cap['base_stamp'],6),payload['native_phase'],payload.get('base_v'),payload['state']))
                elif topic=='/planning/trajectory' and msg.action==1:
                    duration=sum(float(piece.duration) for piece in msg.trajectory)
                    plans[msg.header.stamp.to_sec()].append((duration,msg.singul))
                elif topic.endswith('trajectory_progress'):
                    progress.append((stamp.to_sec(),msg.vector.x))
    prog_t=[p[0] for p in progress]
    by_seq=defaultdict(list)
    for stamp,seq,now,pose,phase,speed,state in statuses:
        i=bisect_right(prog_t,now)-1
        if i<0 or pose not in odometry:continue
        start=progress[i][1]
        blocks=plans.get(start)
        if not blocks:continue
        block=min(len(blocks)-1,int(np.searchsorted(np.cumsum([p[0] for p in blocks]),phase)))
        by_seq[seq].append((stamp,now,odometry[pose],(start,block),blocks[block][1],speed,state))
    return by_seq

original,skipped=r.collect()
cases=defaultdict(list)
for row in original:
    if (not any(row[2]['valid'][1:7]) or row[1].get('state') in
            ('braking_for_new_obstacle_scan','command_hold_or_braking_rejected_by_latest_state_or_map')):
        cases[row[3][0]].append(row)
early=early_inputs()
planner,advisor=kernel(),kernel()
field=None
results, advisories, durations, speed_checks=[],[],[],[]
early_count=0
pending=defaultdict(list)
def check(field,state,cmd,stamp,hit):
    try:
        r.checked_first_step(planner,state,cmd,field,stamp,base_hit=hit,forecast_timing={})
    except ValueError as exc:
        return str(exc)
    return True
for path in sorted(BAGS.glob('geometry_*.bag')):
    with rosbag.Bag(str(path)) as bag:
        for _,wire,_ in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
            try:
                field=r.Snapshot.decode(np.frombuffer(wire[1],'<f8',offset=12),field)
            except r.SnapshotCacheMiss:
                field=None
                continue
            seq=int(field.header[2])
            for t,now,state,identity,gear,speed,old_state in early.get(seq,[]):
                if not hasattr(advisor,'unconfirmed_approach'):continue
                tick=time.monotonic()
                active=advisor.unconfirmed_approach(state,field,now,dict(identity=identity,gear=gear))
                durations.append(1000*(time.monotonic()-tick))
                early_count+=1
                if active:
                    advisories.append(dict(time=r.clock(t),source_map=r.clock(field.header[3]),actual_v=float(state[3]),
                                           original_command=speed,state=old_state))
            for t,status,report,cap,gate,msgs,phase,scale,last,limit in cases.get(seq,[]):
                _,state,now=cap
                diag=status['candidate_diagnostics']
                now=diag.get('plan_time',now)
                state=np.asarray(diag.get('measured_state',state))
                adapter=r.NativeReferenceAdapter(planner,planner,continue_observed_detour=True)
                for msg in msgs:
                    adapter.native.feed(msg,now)
                    adapter.arm_pieces.extend((p.duration,np.asarray(p.data).reshape(8,8,order='F')[2:].copy())
                                              for p in msg.trajectory)
                _,block,end=adapter._base_reference(phase,scale,state[2])
                samples=adapter._base_samples(phase,scale,state[2],block)
                samples=np.asarray(diag.get('native_base_samples',samples))
                arm=adapter._arm_samples(np.minimum(end,phase+scale*planner.dt*np.arange(1,planner.H+1)))
                arm=np.asarray(diag.get('native_arm_reference',arm))
                hit=report['hit_xy']
                ctx=dict(identity=(msgs[0].header.stamp.to_sec(),block),gear=adapter.native.gears[block],
                         base_samples=samples,detour_geometry=adapter._base_samples(phase,1.,state[2],block),
                         resume_distance=adapter.resume_distance,yaw_hold_speed=adapter.yaw_hold_speed,
                         base_obstruction=hit,base_speed_limit=limit,rolling_detour=True)
                for key in ('local_track_id','clearance_track_id'):
                    if key in report:ctx[key]=report[key]
                planner.last_published_base=last
                planner.previous=planner._delivered_arc=planner._obstruction_side=None
                preview=replace(field,hold_obstacle_endpoint_in_preview=True)
                start=time.monotonic()
                result,info=planner.obstruction_arcs(state,samples[:,:4],arm,preview,now,ctx)
                elapsed_ms=1000*(time.monotonic()-start)
                search=info.get('base_obstruction_search',{})
                row=dict(time=r.clock(t),old_state=status['state'],old_selection=status.get('selection'),
                         new_selection=info.get('selection'),profile=search.get('profile'),
                         obstacle_search_ms=round(elapsed_ms,2),source_snapshot=seq)
                results.append(row)
                if result is not None:
                    cmd=result[0][0].copy()
                    row.update(command=cmd[:2].tolist(),source_verification=check(field,state,cmd,now,hit))
                    if search.get('forecast_comparison'):
                        row.update(evidence=search['forecast_comparison'],move_s=search['braked_move_s'],
                                   candidate_templates=search['braked_templates'],template=search['first_step_template'])
                    if gate:
                        row['delivery_snapshot']=gate[0]
                        pending[gate[0]].append((row,cmd,gate,hit))
                if gate and gate[0]==5801 and status['state']=='command_hold_or_braking_rejected_by_latest_state_or_map':
                    for speed in (gate[1][3],.20,.18,.16,.14,.125):
                        state_variant=gate[1].copy()
                        state_variant[3]=speed
                        row_v=dict(v_m_s=float(speed))
                        speed_checks.append(row_v)
                        pending[gate[0]].append((row_v,np.zeros(8),(gate[0],state_variant,gate[2]),hit))
            for row,cmd,gate,hit in pending.pop(seq,[]):
                row['delivery_verification']=check(field,gate[1],cmd,gate[2],hit)
output=dict(capture=BAGS.name,kernel_sha256=kernel_sha,adapter_sha256=adapter_sha,release=args.release,
            method='Recorded obstacles, active native trajectory, measured poses, original slow-layer speed cap and prior command. Each detour replay starts at the measured pose; no closed-loop claim. Same plan-time geometry and strict 0.30s lease plus brake on original measured delivery snapshot. Early advisory uses sequential native snapshots and source odometry. Snapshot 5801 sensitivity holds everything but speed fixed.',
            detours=results,early_eligible_cycles=early_count,early_advisories=advisories,
            early_compute_ms_p50_p95_p99=np.percentile(durations,[50,95,99]).tolist() if durations else [],
            brake_at_fixed_pose=speed_checks,unmatched_delivery_sequences=list(pending))
args.output.write_text(json.dumps(output,indent=2)+'\n')
wins=[x for x in results if x['profile']=='braked_progress']
print('detours',len(results),'braked_progress',len(wins),'strict verification',
      sum(x.get('source_verification') is True and x.get('delivery_verification') is True for x in wins),
      'early',len(advisories),'/',early_count,'brake tests',speed_checks,flush=True)

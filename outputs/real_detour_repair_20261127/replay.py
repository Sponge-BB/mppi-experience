"""Re-evaluate the recorded left/right searches at their measured poses, without a ROS master."""
import argparse
from bisect import bisect_right
from collections import Counter
from dataclasses import replace
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import struct
import sys
import time

import numpy as np
import rosbag
import yaml

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
BAGS = WS/'experiments/online_remani_validation/results/real_test_20261127-091736'
sys.path[:0] = [str(WS/'src/mm_remani/scripts'), str(WS/'src/mm_remani/scripts/mppi')]
from active_arm_mppi import Snapshot, WholeBodyMPPI
from active_arm_model import PiperArmModel
from native_reference_adapter import NativeReferenceAdapter
from whole_body_mppi import checked_first_step, base_command


def clock(t):
    return datetime.fromtimestamp(t).strftime('%H:%M:%S.%f')[:-3]


def wire(raw):
    buf = raw[1]
    offset = 4
    for _ in range(struct.unpack_from('<I', buf, 0)[0]):
        offset += 12 + struct.unpack_from('<I', buf, offset)[0]
    return np.frombuffer(buf, '<f8', count=struct.unpack_from('<I', buf, offset+4)[0], offset=offset+8)


def prepare(cache):
    status = []
    curves = {}
    progress, limits = [], []
    base, joints = {}, {}
    for f in sorted(BAGS.glob('core_*.bag'), key=lambda p:int(p.stem.split('_')[1])):
        with rosbag.Bag(str(f)) as bag:
            if not bag.get_message_count() or clock(bag.get_end_time()) < '09:25:20' or clock(bag.get_start_time()) > '09:27:34':
                continue
            for topic, m, rt in bag.read_messages(['/mppi/status','/odom','/joint_states_single','/planning/trajectory','/planning/safety_speed_limit','/mm_controller_node/trajectory_progress']):
                t = rt.to_sec()
                if topic == '/mppi/status':
                    x=json.loads(m.data); d=x['candidate_diagnostics']; a=x.get('base_obstruction_search') or d.get('base_obstruction_search',{})
                    if a and 'valid' in a:
                        status.append((t,x,a))
                elif topic == '/planning/trajectory' and m.action == 1:
                    curves.setdefault(m.header.stamp.to_sec(), []).append((t,m))
                elif topic.endswith('trajectory_progress'):
                    progress.append((t,m.vector.x))
                elif topic.endswith('limit'):
                    limits.append((t,m.data))
                elif topic == '/odom':
                    q=m.pose.pose.orientation; pos=m.pose.pose.position
                    base[round(m.header.stamp.to_sec(),6)]=[pos.x,pos.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),m.twist.twist.linear.x,m.twist.twist.angular.z]
                elif topic == '/joint_states_single':
                    idx=[m.name.index('joint'+str(i)) for i in range(1,7)]
                    joints[round(m.header.stamp.to_sec(),6)]=[m.position[i] for i in idx]+[m.velocity[i] for i in idx]
    states=[]
    for t,x,a in status:
        d=x['candidate_diagnostics']; c=d['capture_inputs']; seq=int(c['snapshot_header'][2]); now=d.get('plan_time',c['checked_at'])
        state=base[round(c['base_stamp'],6)]+joints[round(c['joint_stamp'],6)]
        if 'measured_state' in d:
            if not np.allclose(state,d['measured_state'],atol=2e-6):
                print('diagnostic vs capture',clock(t),np.round(np.asarray(state)-d['measured_state'],4),flush=True)
            state=d['measured_state']
        source=next(v for at,v in reversed(progress) if at<=now)
        cap=x.get('base_safety_speed_limit', next((v for at,v in reversed(limits) if at<=now),None))
        phase=x.get('native_phase',d.get('native_phase')); scale=x.get('native_time_scale',d.get('native_time_scale'))
        if phase is None: phase=d['native_phase']; scale=d['native_time_scale']
        states.append((t,now,seq,source,phase,scale,state,cap,x,a))
    selected={row[2] for row in states}
    delivery={}
    for row in states:
        details=row[-2]['candidate_diagnostics'].get('checked_inputs',{})
        if details.get('snapshot_header') and 'base_stamp' in details and 'joint_stamp' in details:
            seq=int(details['snapshot_header'][2]); b=base.get(round(details['base_stamp'],6)); j=joints.get(round(details['joint_stamp'],6))
            if b is not None and j is not None:
                selected.add(seq); delivery[row[0]]=(seq,b+j,details['checked_at'])
    fields={}; prev=None
    for f in sorted(BAGS.glob('geometry_*.bag'),key=lambda p:int(p.stem.split('_')[1])):
        with rosbag.Bag(str(f)) as bag:
            if not bag.get_message_count() or bag.get_end_time()<states[0][0]-7 or bag.get_start_time()>states[-1][0]+1:continue
            for _,m,t in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
                if t.to_sec()>states[-1][0]+1:break
                x=wire(m)
                if prev is None and not x[20]:continue
                prev=Snapshot.decode(x,prev)
                if int(x[2]) in selected:fields[int(x[2])]=prev
    assert set(fields)==selected and len(states)==114,(len(fields),len(selected),len(states))
    for key,messages in curves.items():
        encoded=[]
        for t,m in messages:
            data=io.BytesIO();m.serialize(data);encoded.append((t,data.getvalue()))
        curves[key]=encoded
    with cache.open('wb') as stream:pickle.dump((states,fields,curves,delivery),stream,protocol=4)


def run(cache, output):
    from quadrotor_msgs.msg import PolynomialTraj
    with cache.open('rb') as stream: states,fields,raw_curves,delivery=pickle.load(stream)
    curves={key:[(t,PolynomialTraj().deserialize(blob)) for t,blob in rows] for key,rows in raw_curves.items()}
    cfg=yaml.safe_load((BAGS/'meta/end-params.yaml').read_text());p=cfg['whole_body_mppi']
    model=PiperArmModel.from_parameters(cfg['remani_planner_node']);model.lower[5]=max(-.35,model.lower[5]);model.upper[5]=min(.35,model.upper[5])
    k=WholeBodyMPPI(model,p['base_limits'],(model.lower,model.upper,p['arm_velocity'],p['arm_acceleration']),p['postures'],horizon=p['horizon'],step=1/p['rate_hz'],random_samples=p['random_samples'])
    rows=[]; oldsource=None
    for t,now,seq,start,phase,scale,state,cap,x,a in states:
        s=np.array(state);d=x['candidate_diagnostics']; obs=replace(fields[seq],hold_obstacle_endpoint_in_preview=True)
        adapter=NativeReferenceAdapter(k,k,continue_observed_detour=True)
        for at,m in curves[start]:
            if at<=now:
                adapter.native.feed(m,at)
                adapter.arm_pieces.extend((piece.duration,np.asarray(piece.data).reshape(8,8,order='F')[2:].copy()) for piece in m.trajectory)
        ref,block,end=adapter._base_reference(phase,scale,s[2]);base=adapter._base_samples(phase,scale,s[2],block)
        arm=adapter._arm_samples(np.minimum(end,phase+scale*k.dt*np.arange(1,k.H+1)))
        if 'native_base_samples' in d:assert np.allclose(base,d['native_base_samples'],atol=2e-4),clock(t)
        if 'native_arm_reference' in d:assert np.allclose(arm,d['native_arm_reference'],atol=2e-4),clock(t)
        ctx=dict(identity=(start,block),gear=adapter.native.gears[block],base_obstruction=np.array(a['hit_xy']),base_samples=base,resume_distance=adapter.resume_distance,yaw_hold_speed=adapter.yaw_hold_speed,base_speed_limit=cap if cap is not None and cap>=0 else None,detour_geometry=adapter._base_samples(phase,1,s[2],block))
        for key in ('local_track_id','clearance_track_id'):
            if key in a:ctx[key]=a[key]
        if start!=oldsource:k.previous=None;k._obstruction_side=None
        oldsource=start
        bw=time.monotonic()
        result, info=k.obstruction_arcs(s,ref,arm,obs,now,ctx)
        elapsed=1000*(time.monotonic()-bw)
        search=info.get('base_obstruction_search',info);v=w=None;check='no arc'; accepted=False
        if result is not None:
            cmd=result[0][0].copy();cmd[:2]=base_command(cmd,k.limits)
            if ctx['base_speed_limit'] is not None:
                cmd[0]=np.clip(cmd[0],-ctx['base_speed_limit'],ctx['base_speed_limit'])
                if ctx['base_speed_limit']<=.001:cmd[:2]=0.
            try:
                strict=replace(obs,hold_obstacle_endpoint_in_preview=False)
                opt={'base_hit':np.array(a['hit_xy'])}
                opts=search.get('pass_gap_comparison')
                if opts in ('passing_bottleneck','parallel_corridor'):opt['minimum_external_gap']=(3 if opts=='passing_bottleneck' else 2)*strict.header[11]
                checked_first_step(k,s,cmd,strict,now,**opt)
                check='pass';accepted=True;v,w=map(float,cmd[:2])
            except ValueError as e:check=str(e)
        gate='not recorded' if t not in delivery else 'no proposal'
        if accepted and t in delivery:
            seq2,s2,t2=delivery[t]
            try:
                checked_first_step(k,np.asarray(s2),cmd,replace(fields[seq2],hold_obstacle_endpoint_in_preview=False),t2,**opt)
                gate='pass'
            except ValueError as e:gate=str(e)
        row=dict(delivery_geometry=gate,time=clock(t),seq=seq,goal=2 if clock(t)<'09:26' else 4 if clock(t)<'09:27' else 6,old_state=x['state'],old_profile=a.get('profile'),old_selection=x.get('selection'),old_v=x.get('base_v'),old_w=x.get('base_w'),basic_match=list(search.get('valid',[]))[:len(a['valid'])]==a['valid'],new_profile=search.get('profile'),new_selection=info.get('selection'),source_lease_brake=check,new_v=v,new_w=w,solve_ms=round(elapsed,2))
        # Advance continuity only after this replay's source-time first-command safety check.
        if accepted and gate=='pass' and row['new_selection']=='obstruction_arc' and 'arc_template' in search and hasattr(k,'note_delivered_arc'):
            k.note_delivered_arc(search,np.asarray(delivery[t][1]),delivery[t][2])
        rows.append(row)
    artifact=dict(method='Measured pose, arm, same recorded explicit obstacle hit, rate, native polynomial/phase, map sequence, watchdog/braking at source and at delivery when its measured state/map were recorded (same occupied hit kept throughout). Fixed recorded states, not closed-loop motion. Side-search runs only; later fallback/delivery changes in the real graph are excluded.',hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [WS/'src/mm_remani/scripts/mppi/active_arm_mppi.py',WS/'src/mm_remani/scripts/whole_body_mppi.py']},rows=rows)
    output.write_text(json.dumps(artifact,indent=2)+'\n')
    print(len(rows),Counter(r['source_lease_brake'] for r in rows),sum(r['basic_match'] for r in rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    if not a.cache.is_file():prepare(a.cache)
    run(a.cache,a.output)

"""Run the 28 November recorded obstacle decisions on the captured state and previously sent commands."""
import argparse
from bisect import bisect_right
from collections import Counter, deque
from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import rosbag
import yaml

ROOT = Path(__file__).resolve().parents[2]
BAGS = ROOT/'experiments/online_remani_validation/results/real_test_20261128-130454'
SCRIPTS = ROOT/'src/mm_remani/scripts'
sys.path[:0] = [str(SCRIPTS),str(SCRIPTS/'mppi')]
from native_reference_adapter import NativeReferenceAdapter
from active_arm_model import PiperArmModel
from active_arm_mppi import WholeBodyMPPI, Snapshot, SnapshotCacheMiss
from whole_body_mppi import checked_first_step, base_command


def clock(t):
    return datetime.fromtimestamp(t).strftime('%H:%M:%S.%f')[:-3]


def collect():
    odom, joints, curves, cmd, progress, limits, decisions = {}, {}, {}, [], [], [], []
    topics=['/mppi/status','/odom','/joint_states_single','/cmd_vel','/planning/safety_speed_limit',
            '/planning/trajectory','/mm_controller_node/trajectory_progress']
    for f in sorted(BAGS.glob('core_*.bag')):
        with rosbag.Bag(str(f)) as bag:
            for topic,m,stamp in bag.read_messages(topics):
                t=stamp.to_sec()
                if topic=='/mppi/status':
                    payload=json.loads(m.data)
                    d=payload['candidate_diagnostics']
                    search=payload.get('base_obstruction_search') or d.get('base_obstruction_search')
                    if search and 'hit_xy' in search and 'valid' in search:
                        decisions.append((t,payload,search))
                elif topic=='/cmd_vel':
                    cmd.append((t,(m.linear.x,m.angular.z)))
                elif topic=='/planning/safety_speed_limit':
                    limits.append((t,m.data))
                elif topic=='/planning/trajectory' and m.action==1:
                    curves.setdefault(m.header.stamp.to_sec(),[]).append((t,m))
                elif topic=='/odom':
                    p=m.pose.pose.position
                    q=m.pose.pose.orientation
                    odom[round(m.header.stamp.to_sec(),6)]=[p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),m.twist.twist.linear.x,m.twist.twist.angular.z]
                elif topic=='/joint_states_single':
                    ix=[m.name.index('joint'+str(i)) for i in range(1,7)]
                    joints[round(m.header.stamp.to_sec(),6)]=[m.position[i] for i in ix]+[m.velocity[i] for i in ix]
                elif topic.endswith('trajectory_progress'):
                    progress.append((t,(m.vector.x,m.vector.y,m.vector.z)))
    def latest(rows,t):
        i=bisect_right([z[0] for z in rows],t)-1
        return rows[i] if i>=0 else (None,None)
    def measured(c):
        if not c or not c.get('snapshot_header'):return None
        b=odom.get(round(c['base_stamp'],6))
        j=joints.get(round(c['joint_stamp'],6))
        return (int(c['snapshot_header'][2]),np.array(b+j),c['checked_at']) if b and j else None
    out=[]; skips=Counter()
    for t,x,s in decisions:
        d=x['candidate_diagnostics'];cap=measured(d.get('capture_inputs'));delivery=measured(d.get('checked_inputs'))
        if not cap:skips['missing measured source']+=1;continue
        now=cap[2]; start,phase,scale=latest(progress,now)[1]
        known=[m for tm,m in curves.get(start,[]) if tm<=now]
        if not known:skips['no matching native reference']+=1;continue
        phase=x.get('native_phase',d.get('native_phase',phase))
        scale=x.get('native_time_scale',d.get('native_time_scale',scale))
        if phase is None or scale is None:skips['no native phase']+=1;continue
        limit=latest(limits,now)[1]
        out.append((t,x,s,cap,delivery,known,phase,scale,latest(cmd,now),None if limit is None or limit<0 else limit))
    return out,skips


def main(target):
    rows,skips=collect(); queue=deque(rows)
    cfg=yaml.safe_load((BAGS/'meta/vehicle-live-parameters.yaml').read_text())
    model=PiperArmModel.from_parameters(cfg['remani_planner_node'], ROOT/'src/my_description/robot/mm.urdf',
                                        ROOT/'src/mm_remani/config/mppi_shoulder_wrist_proxy.json')
    model.lower[5]=max(-.35,model.lower[5]);model.upper[5]=min(.35,model.upper[5])
    p=cfg['whole_body_mppi']
    kernel=WholeBodyMPPI(model,p['base_limits'],(model.lower,model.upper,p['arm_velocity'],p['arm_acceleration']),
                         p['postures'],horizon=p['horizon'],step=1/p['rate_hz'],random_samples=p['random_samples'])
    previous=None; recent={};results=[];identity=None
    for f in sorted(BAGS.glob('geometry_*.bag')):
        if not queue:break
        with rosbag.Bag(str(f)) as bag:
            if bag.get_message_count()==0 or bag.get_end_time()<queue[0][0]-10:continue
            for _,wire,_ in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
                values=np.frombuffer(wire[1],'<f8',offset=12)
                try: previous=Snapshot.decode(values,previous)
                except SnapshotCacheMiss:continue
                seq=int(previous.header[2]);recent[seq]=previous
                recent.pop(seq-12,None)
                while queue:
                    t,x,s,cap,gate,msgs,phase,scale,last,limit=queue[0]
                    if max(cap[0],gate[0] if gate else 0)>seq:break
                    queue.popleft()
                    if cap[0] not in recent or (gate and gate[0] not in recent):
                        skips['source or delivery snapshot unavailable']+=1;continue
                    _,state,now=cap
                    adapter=NativeReferenceAdapter(kernel,kernel,continue_observed_detour=True)
                    for m in msgs:
                        adapter.native.feed(m,now)
                        adapter.arm_pieces.extend((piece.duration,np.asarray(piece.data).reshape(8,8,order='F')[2:].copy()) for piece in m.trajectory)
                    _,block,end=adapter._base_reference(phase,scale,state[2])
                    samples=adapter._base_samples(phase,scale,state[2],block)
                    arm=adapter._arm_samples(np.minimum(end,phase+scale*kernel.dt*np.arange(1,kernel.H+1)))
                    hit=np.asarray(s['hit_xy']);key=(msgs[0].header.stamp.to_sec(),block)
                    if key!=identity:kernel.previous=None;kernel._obstruction_side=None
                    identity=key;kernel.last_published_base=last
                    ctx=dict(identity=key,gear=adapter.native.gears[block],base_samples=samples,
                             resume_distance=adapter.resume_distance,yaw_hold_speed=adapter.yaw_hold_speed,
                             detour_geometry=adapter._base_samples(phase,1.,state[2],block),base_speed_limit=limit)
                    if 'local_track_id' in s:ctx['local_route_track']=(s['local_track_id'],hit)
                    else:ctx['base_obstruction']=hit
                    if 'clearance_track_id' in s:ctx['clearance_track_id']=s['clearance_track_id']
                    preview=replace(recent[cap[0]],hold_obstacle_endpoint_in_preview=True)
                    began=time.monotonic();ctx['refinement_deadline']=began+p['deadline_s']-.025
                    result,info=kernel.plan(state,samples[:,:4],arm,preview,now,tracking=ctx)
                    row=dict(time=clock(t),old_state=x['state'],old_v=x.get('base_v'),old_w=x.get('base_w'),
                             old_side=x.get('selected_family'),seq=cap[0],selection=info.get('selection'),
                             side=info.get('selected_family'),profile=(info.get('base_obstruction_search') or {}).get('profile'),
                             solve_ms=round((time.monotonic()-began)*1000,2))
                    if result is not None:
                        command=result[0][0].copy();command[:2]=base_command(command,kernel.limits)
                        if limit is not None:command[0]=np.clip(command[0],-limit,limit)
                        if limit is not None and limit<=.001:command[:2]=0.
                        row.update(v=float(command[0]),w=float(command[1]))
                        for label,data in [('source',cap),('delivery',gate)]:
                            if data is None:continue
                            field,pose,when=data
                            try:checked_first_step(kernel,pose,command,recent[field],when,base_hit=hit)
                            except ValueError as err:row[label]=str(err)
                            else:row[label]='pass'
                        search=info.get('base_obstruction_search') or {}
                        if row.get('delivery')=='pass' and info.get('selection')=='obstruction_arc' and 'arc_template' in search:
                            kernel.note_delivered_arc(search,gate[1],gate[2])
                    results.append(row)
                if not queue:break
    assert len(results)>100 and not queue,(len(results),len(queue),skips)
    target.write_text(json.dumps(dict(method='Recorded native reference, measured robot states, original slow-layer cap, last real published speed, recorded blocker. Both local and direct detour entries. Source and available delivery geometry/strict braking evaluated; fixed poses, no feedback from counterfactual command.',skipped=dict(skips),rows=results),indent=2))
    print('decisions',len(results),'delivery',Counter(r.get('delivery') for r in results),'skipped',skips,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('target',type=Path);main(parser.parse_args().target)

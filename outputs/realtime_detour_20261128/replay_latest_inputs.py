"""Read-only control-interval reconstruction on the recorded path and sensor observations."""
import argparse
from bisect import bisect_right
from collections import Counter,deque
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np
import rosbag
import yaml

parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
parser.add_argument('--controller',type=Path)
args=parser.parse_args()
root=Path.cwd()
sys.path[:0]=[str(root/'outputs/realtime_detour_20261128'),str(root/'src/mm_remani/scripts'),
              str(root/'src/mm_remani/scripts/mppi')]
if args.controller:
    spec=importlib.util.spec_from_file_location('active_arm_mppi',args.controller)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
import replay_decisions as replay
from active_arm_mppi import WholeBodyMPPI,Snapshot,SnapshotCacheMiss
from native_reference_adapter import NativeReferenceAdapter
from whole_body_mppi import checked_first_step,base_command

cfg=yaml.safe_load((replay.BAGS/'meta/vehicle-live-parameters.yaml').read_text())
p=cfg['whole_body_mppi']
model=replay.PiperArmModel.from_parameters(cfg['remani_planner_node'],root/'src/my_description/robot/mm.urdf',
                                         root/'src/mm_remani/config/mppi_shoulder_wrist_proxy.json')
model.lower[5],model.upper[5]=-.35,.35
def kernel():
    return WholeBodyMPPI(model,p['base_limits'],(model.lower,model.upper,p['arm_velocity'],p['arm_acceleration']),
                         p['postures'],horizon=p['horizon'],step=1./p['rate_hz'],random_samples=p['random_samples'])
rows,skips=replay.collect()
# Restrict to independent physical detour episodes; later stop/cancellations are separately counted.
windows=[(1795842494.2,1795842498.6),(1795842555.0,1795842576.4)]
rows=[r for r in rows if any(a<=r[3][2]<b for a,b in windows)]
sources,changes,limits,goals=[],[],[],[]
for path in sorted(replay.BAGS.glob('core_*.bag')):
    with rosbag.Bag(str(path)) as bag:
        for name,m,stamp in bag.read_messages(['/planning/mppi_base_obstruction','/planning/trajectory',
                                               '/planning/safety_speed_limit','/move_base_simple/goal']):
            t=stamp.to_sec()
            if name.endswith('obstruction'):sources.append((t,m))
            elif name.endswith('trajectory'):changes.append((t,m))
            elif name.endswith('goal'):goals.append((t,m))
            else:limits.append((t,m))
stamps={id(a):[t for t,_ in a] for a in [sources,changes,limits,goals]}
def latest(a,t):
    i=bisect_right(stamps[id(a)],t)-1
    return a[i] if i>=0 else (0,None)
def adapter_at(row, last_adapter, clock):
    t,x,s,cap,gate,msgs,phase,scale,last,lim=row
    _,state,now=cap
    key=tuple((m.header.stamp.to_nsec(),m.trajectory_id) for m in msgs)
    if last_adapter is None or last_adapter[0]!=key:
        k=kernel()
        a=NativeReferenceAdapter(k,k,clock=lambda:clock[0],continue_observed_detour=True)
        a.active=True
        gt,goal=latest(goals,now)
        a.goal_stamp=goal.header.stamp.to_sec();a.goal_received=gt
        for msg in msgs:
            # Use original curve ingestion time when known; no invented ready interval.
            tm=next((tt for tt,mm in reversed(changes) if tt<=now and mm.action==1
                        and mm.header.stamp==msg.header.stamp and mm.trajectory_id==msg.trajectory_id),now)
            a.native.feed(msg,tm)
            a.arm_pieces.extend((q.duration,np.array(q.data).reshape((8,8),order='F')[2:]) for q in msg.trajectory)
        a.revision=a.native.revision
        a.goal_pose=None  # terminal rejoin is outside the selected obstacle windows
        last_adapter=key,a,k
    _,a,k=last_adapter
    a.progress=(now,phase,scale)  # diagnostic's source-sampled native phase; gate extrapolates in clock
    a.base_speed_limit=lim
    k.last_published_base=last  # last command on the recorded path, not a counterfactual plant
    return last_adapter
def feed_hint(a,t,previous):
    ti,m=latest(sources,t)
    if m is not None and ti!=previous:a.feed_base_obstruction(m,t)
    return ti
def gate(a,k,row,info,result,new):
    _,_,_,cap,closing,msgs,_,_,_,lim=row
    if result is None:return 'no_action'
    if closing is None:return 'no_recorded_delivery'
    seq,state,t=closing
    if (latest(changes,cap[2])[0]!=latest(changes,t)[0] or
        latest(goals,cap[2])[0]!=latest(goals,t)[0]):return 'reference_changed'
    if not new.fresh(t):return 'stale'
    search=info.get('base_obstruction_search',{}); local=search.get('local_track_id')
    hit=a.detour_hit(t,new,state) if search else None
    if local is not None:
        linked=a.route_track_at(t,new,state)
        hit=linked[1] if linked is not None and linked[0]==local else None
    cmd=result[0][0].copy()
    cmd[:2]=base_command(cmd,k.limits)
    _,m=latest(limits,t)
    if m and 0<=m.data<=.001:cmd[:2]=0.
    elif m and m.data>0:cmd[0]=np.clip(cmd[0],-m.data,m.data)
    try:
        checked = checked_first_step(k,state,cmd,new,t,base_hit=hit)
        if np.max(np.abs(checked[5:11]-state[5:11])) > .03:
            return 'arm_target_exceeds_current_feedback_lead'
    except ValueError as err:return str(err)
    moving_bypass = info.get('selection') in ('obstruction_arc', 'obstruction_retreat')
    latest_status = a.status(t, float(state[2]), current_local_detour=moving_bypass and local is not None and hit is not None)
    if latest_status['reference_status'] != 'native_reference_ready':
        return latest_status['reference_status']
    if latest_status['native_gear_block'] != info['native_gear_block']:
        return 'native_gear_changed_before_delivery'
    if info.get('selection') in ('obstruction_arc', 'obstruction_retreat'):
        if hit is None or np.linalg.norm(np.asarray(search['hit_xy'])-hit)>2*new.header[11]:return 'hit_changed'
        ranked=search.get('clearance_track_id')
        if ranked is not None and a.clearance_track_at(t,new,state)!=ranked:return 'ranked_track_changed'
        expected=info.get('observed_detour_track_id')
        if expected is not None and (a.observed_detour is None or a.observed_detour['identity'][2]!=expected):return 'observed_track_changed'
    if info.get('selection')=='obstruction_arc' and np.linalg.norm(cmd[:2])>1e-6:
        if 'arc_template'in search:k.note_delivered_arc(search,state,t)
        a.mark_detour_delivered(t,new,state,info.get('selected_family'),
            search.get('track_id') if search.get('profile')=='alongside' else None)
    return 'pass'
out=[];q=deque(rows); cached={};previous=None;last_adapter=None;last_hint=-1;clock=[0.]
for f in sorted(replay.BAGS.glob('geometry_*.bag')):
    with rosbag.Bag(str(f)) as bag:
        for _,msg,_ in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
            try:previous=Snapshot.decode(np.frombuffer(msg[1],dtype='<f8',offset=12),previous)
            except SnapshotCacheMiss:continue
            seq=int(previous.header[2]);cached[seq]=previous;cached.pop(seq-12,None)
            while q and max(q[0][3][0],q[0][4][0] if q[0][4] else 0)<=seq:
                r=q.popleft(); receipt,x,s,cap,end,_,_,_,_,_=r
                if cap[0] not in cached or end and end[0] not in cached:continue
                _,state,now=cap;clock[0]=now
                old_adapter=last_adapter
                last_adapter=adapter_at(r,last_adapter,clock)
                if last_adapter is not old_adapter:last_hint=-1
                _,a,k=last_adapter
                last_hint=feed_hint(a,now,last_hint)
                snap=replace(cached[cap[0]],hold_obstacle_endpoint_in_preview=True)
                hit=a.obstruction_at(now)
                direct=hit is not None or a.detour_hit(now,snap,state) is not None
                start=time.monotonic()
                result,info=a.plan(state,np.zeros((2,4)),state[5:11],snap,now,start+p['deadline_s']-.016)
                elapsed=1000.*(time.monotonic()-start)
                if end:
                    clock[0]=end[2]
                    last_hint=feed_hint(a,end[2],last_hint)
                search=info.get('base_obstruction_search',{})
                mode='local' if 'local_track_id' in search else ('slow_hint' if direct and search else 'other')
                status=gate(a,k,r,info,result,cached[end[0]] if end else None)
                out.append(dict(seq=cap[0],receipt=replay.clock(receipt),entrance=mode,
                    recorded_entrance='local' if 'local_track_id' in s else 'slow_hint',track=search.get('track_id'),
                    selection=info.get('selection'),selected=info.get('selected_family'),profile=search.get('profile'),
                    first=np.asarray(result[0][0,:2]).round(4).tolist() if result is not None else None,
                    predictive=search.get('encounter_xy'),gate=status,plan_ms=round(elapsed,2)))
            if not q:break
    if not q:break
summary=dict(count=len(out),entries=dict(Counter(r['entrance'] for r in out)),gates=dict(Counter(r['gate'] for r in out)),
             by_entry={k:dict(Counter(r['gate'] for r in out if r['entrance']==k)) for k in ('local','slow_hint')},
             by_selection={str(k):dict(Counter(r['gate'] for r in out if r['selection']==k)) for k in set(r['selection'] for r in out)},
             timing_ms=dict(zip(['p50','p95','max'],np.percentile([r['plan_ms'] for r in out],[50,95,100]).round(2))))
args.output.write_text(json.dumps(dict(summary=summary,rows=out),indent=2))
print(summary)

"""Replay the post-pass direction guard on recorded commands without driving a ROS node."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import genpy
import numpy as np
import rosbag

out = Path(__file__).resolve().parent
ws = out.parents[2]
sys.path.insert(0, str(ws/'src/mm_remani/scripts/mppi'))
parser = argparse.ArgumentParser()
parser.add_argument('directory', type=Path)
parser.add_argument('--adapter-dir', type=Path)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
if args.adapter_dir:
    sys.path.insert(0, str(args.adapter_dir))
from active_arm_mppi import Snapshot, SnapshotCacheMiss
from active_arm_model import PiperArmModel
from native_reference_adapter import NativeReferenceAdapter

p = args.directory
events = [json.loads(line) for line in (p/'control_events.jsonl').open()]
commands = [(r['ros_time'], r['data']) for r in events if r['kind'] == 'mppi_full'
            and r['data']['state']=='command_delivered' and r['data'].get('reference_source')=='native_polynomial']
returns = [(t,s) for t,s in commands if (s.get('pass_guidance') or {}).get('stage')=='rejoin']
cfg=json.loads((p/'runtime_vehicle_params.json').read_text())
model=PiperArmModel.from_parameters(cfg['remani_planner_node'],ws/'src/my_description/robot/mm.urdf',
                                    ws/'src/mm_remani/config/mppi_shoulder_wrist_proxy.json')
kernel=SimpleNamespace(model=model,previous=None,H=20,dt=.15)
adapter=NativeReferenceAdapter(kernel,kernel,continue_observed_detour=True)
states,stationary={},{}
with rosbag.Bag(str(p/'planning.bag')) as bag:
    for topic,msg,t in bag.read_messages(['/sim/odom','/sim/navigation_goal','/planning/trajectory']):
        if topic == '/sim/navigation_goal':
            adapter.feed_goal(msg,t.to_sec())
        elif topic == '/planning/trajectory':
            if adapter.native.refs:
                raise ValueError('This replay only handles an uninterrupted single-reference recording')
            adapter.feed_trajectory(msg,t.to_sec())
        else:
            pos=msg.pose.pose.position
            q=msg.pose.pose.orientation
            yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
            states[round(msg.header.stamp.to_sec(),6)]=np.array([pos.x,pos.y,yaw])
    if returns:
        needed={int(s['candidate_diagnostics']['checked_inputs']['snapshot_header'][2]) for t,s in returns}
        field=None
        # Warm up stationary-surface evidence well before any candidate delivery.
        for _,wire,t in bag.read_messages(['/mppi/collision_snapshot'],raw=True,
                start_time=genpy.Time.from_sec(returns[0][0]-6.),end_time=genpy.Time.from_sec(returns[-1][0]+.3)):
            try:field=Snapshot.decode(np.frombuffer(wire[1],'<f8',offset=12),field)
            except SnapshotCacheMiss:field=None;continue
            seq=int(field.header[2])
            if seq in needed:stationary[seq]=field.confirmed_single_stationary_track(1)
if not adapter.native.refs:
    raise ValueError('Missing original reference')
curve=adapter._pass_curve_key(0)
counts=Counter(); evidence=[];missing=0;qualifying_returns=0;last15=Counter()
end=1000.+json.loads((p/'result.json').read_text())['simulated_s']
for t,s in commands:
    cap=s['candidate_diagnostics']['capture_inputs'];state=states.get(round(cap['base_stamp'],6))
    if state is None:
        missing+=1
        continue
    d=s['candidate_diagnostics']
    phase,scale=s['native_phase'],s['native_time_scale']
    g=s.get('pass_guidance') or {}
    if g.get('stage')=='rejoin' and scale==0. and abs(s['base_v'])+abs(s['base_w'])>1e-6:
        if stationary.get(int(d['checked_inputs']['snapshot_header'][2])):
            adapter.frozen_rejoin=(curve,phase)
            qualifying_returns+=1
    if not adapter.frozen_rejoin:continue
    sample=adapter._base_samples(phase,scale,state[2],0)[0]
    protected=adapter.frozen_reference_behind(state,0,phase,scale,sample)
    selection=s.get('selection')
    generic=selection not in ('detour_rejoin','obstruction_arc','obstruction_retreat','obstruction_yield')
    if protected:
        key='would_request_new_route' if generic else 'keep_validated_obstacle_action'
        counts[key]+=1
        if t>=end-15.:last15[key]+=1
        if generic and len(evidence)<4:
            evidence.append(dict(ros_time=t,old_mode=s.get('mode'),old_command=[s['base_v'],s['base_w']],
                                 measured_xy_yaw=state.tolist(),reference_xy=sample[:2].tolist(),
                                 native_phase=phase))
print(json.dumps(dict(guard_counts=counts,last15=last15,first=evidence[:1]),ensure_ascii=False))
args.out.write_text(json.dumps(dict(run=str(p),recorded_delivered_commands=len(commands),missing_odometry=missing,
            qualifying_stationary_rejoins=qualifying_returns,qualified_snapshot_count=len(stationary),
            guard_counts=counts,last_15s_guard_counts=last15,first=evidence,
            note='Counterfactual filtering of the original delivered commands. Actual commands after the first request depend on replanning.'),
            indent=2)+'\n')

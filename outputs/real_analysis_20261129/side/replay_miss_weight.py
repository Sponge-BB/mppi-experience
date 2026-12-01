"""Compare deployed arc selection with the projected-miss cost removed in memory.

Run from the workspace with the ROS environment loaded. Each collision snapshot uses
the real vehicle state and the last actually delivered arc. This is a one-step replay.
"""
from copy import copy
from inspect import getsource
from textwrap import dedent
from dataclasses import replace
from pathlib import Path
import json
import sys

import numpy as np
import rosbag
import yaml

OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OUT.parent/'realtime_detour_20261128'))
import replay_decisions as r

r.BAGS = r.ROOT/'experiments/online_remani_validation/results/real_test_20261129-115953'
rows, skipped = r.collect()
rows=[row for row in rows if '12:04:14'<=r.clock(row[0])<'12:05:12']
cfg = yaml.safe_load((r.BAGS/'meta/vehicle-live-parameters.yaml').read_text())
p = cfg['whole_body_mppi']
model = r.PiperArmModel.from_parameters(cfg['remani_planner_node'], r.ROOT/'src/my_description/robot/mm.urdf',
                                         r.ROOT/'src/mm_remani/config/mppi_shoulder_wrist_proxy.json')
model.lower[5] = max(-.35,model.lower[5]); model.upper[5] = min(.35,model.upper[5])
kernel = r.WholeBodyMPPI(model,p['base_limits'],(model.lower,model.upper,p['arm_velocity'],p['arm_acceleration']),
                         p['postures'],horizon=p['horizon'],step=1/p['rate_hz'],random_samples=p['random_samples'])
import active_arm_mppi
production=dedent(getsource(kernel.obstruction_arcs))
def ablation(with_term):
    key='score = cost + 12.*np.maximum(0.,desired_miss-miss)'
    assert production.count(key)==1
    src=production if with_term else production.replace(key,'score = cost.copy()')
    rank='best = sides[np.argmin(score[sides])]'
    assert src.count(rank)==1
    src=src.replace(rank, "self.audit=dict(sides=sides.tolist(), scores=score.tolist(), miss=miss.tolist(), goal_miss=float(desired_miss), reach=float(reach) if matched is not None else None, outer_width=float(outer_width) if matched is not None else None)\n    "+rank)
    ctx=active_arm_mppi.__dict__.copy()
    exec(src,ctx)
    return ctx['obstruction_arcs']
methods=[ablation(True),ablation(False)]
by_seq = {}
for row in rows:
    by_seq.setdefault(row[3][0],[]).append(row)
findings = []
field = None
for path in sorted(r.BAGS.glob('geometry_*.bag')):
    with rosbag.Bag(str(path)) as bag:
        for _, wire, _ in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
            values = np.frombuffer(wire[1],'<f8',offset=12)
            try:
                field = r.Snapshot.decode(values,field)
            except r.SnapshotCacheMiss:
                continue
            seq = int(field.header[2])
            for t,status,reported,cap,gate,msgs,phase,scale,last,limit in by_seq.get(seq,[]):
                _,state,now = cap
                diag = status['candidate_diagnostics']
                now = diag.get('plan_time',now)
                if 'measured_state' in diag:
                    state = np.asarray(diag['measured_state'])
                adapter = r.NativeReferenceAdapter(kernel,kernel,continue_observed_detour=True)
                for m in msgs:
                    adapter.native.feed(m,now)
                    adapter.arm_pieces.extend((q.duration,np.asarray(q.data).reshape(8,8,order='F')[2:].copy()) for q in m.trajectory)
                _,block,end = adapter._base_reference(phase,scale,state[2])
                samples = adapter._base_samples(phase,scale,state[2],block)
                arm = adapter._arm_samples(np.minimum(end,phase+scale*kernel.dt*np.arange(1,kernel.H+1)))
                ref = samples[:,:4]
                if 'native_arm_reference' in diag:
                    arm = np.asarray(diag['native_arm_reference'])
                if 'native_base_samples' in diag:
                    samples = np.asarray(diag['native_base_samples']);ref=samples[:,:4]
                ctx = dict(identity=(msgs[0].header.stamp.to_sec(),block),gear=adapter.native.gears[block],
                           base_samples=samples,detour_geometry=adapter._base_samples(phase,1.,state[2],block),
                           resume_distance=adapter.resume_distance,yaw_hold_speed=adapter.yaw_hold_speed,
                           base_speed_limit=limit,base_obstruction=reported['hit_xy'],rolling_detour=True)
                for k in ('local_track_id','clearance_track_id'):
                    if k in reported: ctx[k]=reported[k]
                preview = replace(field,hold_obstacle_endpoint_in_preview=True)
                kernel.previous=None; kernel._obstruction_side=None
                kernel.last_published_base=last

                kernel._tracking_key=ctx['identity']
                if status.get('state')=='command_delivered' and status.get('selection')=='obstruction_arc' and 'arc_template' in reported:
                    results=[]
                    for method in methods:
                        kernel_copy=copy(kernel)
                        kernel_copy._track_surfaces=list(kernel._track_surfaces)
                        kernel_copy._switch_evidence=None
                        kernel_copy.audit={}
                        result,inf=method(kernel_copy,state,ref,arm,preview,now,ctx.copy())
                        s=inf.get('base_obstruction_search',{})
                        results.append(dict(idx=s.get('arc_template'),side=inf.get('selected_family'),profile=s.get('profile'),gap=s.get('external_gaps_m'),audit=kernel_copy.audit))
                    if gate:
                        kernel.note_delivered_arc(reported,gate[1],gate[2])
                    err=None
                    if reported.get('external_gaps_m') is not None and results[0]['gap'] is not None:
                        err=max(abs(np.asarray(reported['external_gaps_m'])-results[0]['gap']))
                    findings.append(dict(time=r.clock(t),actual_idx=reported.get('arc_template'),all_valid=all(reported['valid']),num=len(reported['valid']),gap_max_error_m=err,with_term=results[0],without=results[1]))
(OUT/'side'/'miss_ablation.json').write_text(json.dumps(dict(method='Recorded measured robot state, native trajectory, last measured command, and previous actually delivered template. Each snapshot independent; compare only rows matching live selection and minimum clearance. Only projected-miss weight set to zero; no changes to real controls or collision constraints. No closed-loop result.',rows=findings),indent=2)+'\n')
print('total',len(findings),'matched',sum(r['with_term']['idx']==r['actual_idx'] for r in findings))

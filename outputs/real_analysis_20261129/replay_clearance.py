"""Compare the same first batch of side arcs against recorded ESDF and forecast components."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import json
import sys

import numpy as np
import rosbag
import yaml

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent/'realtime_detour_20261128'))
import replay_decisions as r

r.BAGS = r.ROOT/'experiments/online_remani_validation/results/real_test_20261129-115953'
rows, skipped = r.collect()
cfg = yaml.safe_load((r.BAGS/'meta/vehicle-live-parameters.yaml').read_text())
p = cfg['whole_body_mppi']
model = r.PiperArmModel.from_parameters(cfg['remani_planner_node'], r.ROOT/'src/my_description/robot/mm.urdf',
                                         r.ROOT/'src/mm_remani/config/mppi_shoulder_wrist_proxy.json')
model.lower[5] = max(-.35,model.lower[5]); model.upper[5] = min(.35,model.upper[5])
kernel = r.WholeBodyMPPI(model,p['base_limits'],(model.lower,model.upper,p['arm_velocity'],p['arm_acceleration']),
                         p['postures'],horizon=p['horizon'],step=1/p['rate_hz'],random_samples=p['random_samples'])
by_seq = {}
for row in rows:
    by_seq.setdefault(row[3][0],[]).append(row)
findings = []
for_range = sorted(by_seq)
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
            for t,status,reported,cap,_,msgs,phase,scale,last,limit in by_seq.get(seq,[]):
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
                kernel.previous=None; kernel._delivered_arc=None; kernel._obstruction_side=None
                kernel.last_published_base=last
                batch={}
                def query(spheres,times):
                    raw = r.Snapshot.query(preview,spheres,times)
                    if batch:
                        return raw
                    starts = np.flatnonzero(np.isclose(times,now,rtol=0,atol=1e-6))
                    if len(starts)!=len(reported['valid']):
                        batch['different_template_count']=len(starts)
                        return raw
                    h = preview.header.copy(); h[25:28]=0.
                    for key,snap in [('full',preview),('static',replace(preview,groups=[],track_ids=())),
                        ('unchanged_motion_no_growth',replace(preview,header=h)),
                        ('hold_observed_surface_no_growth',replace(preview,header=h,groups=[
                            (np.zeros_like(v),tree) for v,tree in preview.groups]))]:
                        gaps=raw[0] if key=='full' else r.Snapshot.query(snap,spheres,times)[0]
                        batch[key]=np.minimum.reduceat(gaps,starts).round(5).tolist()
                        batch['start_'+key]=round(float(gaps[0]),5)
                    # All geometry samples and the braking tail stay in the test.
                    # Only hold the uncertainty at its current 1.5 s horizon value.
                    capped_time = np.minimum(times,preview.header[18]+preview.header[16])
                    capped = r.Snapshot.query(preview,spheres,capped_time)[0]
                    batch['hold_margin_at_forecast_horizon']=np.minimum.reduceat(capped,starts).round(5).tolist()
                    batch['first_violation_s']=[round(float(times[a+np.flatnonzero(raw[0][a:b]<0)[0]]-now),3)
                        if np.any(raw[0][a:b]<0) else None for a,b in zip(starts,[*starts[1:],len(times)])]
                    batch['min_t_full']= [round(float(times[a+int(np.argmin(raw[0][a:b]))]-now),3) for a,b in zip(starts,[*starts[1:],len(times)])]
                    return raw
                preview.query=query
                if r.clock(t)=='12:04:33.924':
                    audit={}
                    tracked=('sides','signs','progress','avoiding','advance','route_excursion','valid','score','best','pass_side','continuing','miss')
                    def local_snapshot(frame,event,arg):
                        if frame.f_code is not kernel.obstruction_arcs.__func__.__code__:
                            return None
                        if (event=='line' and frame.f_lineno in (1315,1517,1523,1566)) or event=='return':
                            audit[str(frame.f_lineno)]={k:(v.tolist() if hasattr(v,'tolist') else v)
                                for k,v in frame.f_locals.items() if k in tracked}
                        return local_snapshot
                    sys.settrace(local_snapshot)
                    try:
                        _,info=kernel.obstruction_arcs(state,ref,arm,preview,now,ctx)
                    finally:
                        sys.settrace(None)
                    (OUT/'side'/'score_at_120433.json').write_text(json.dumps(dict(
                        time=r.clock(t),replay_starting_side_memory=None,reported=reported,
                        reported_selection=status.get('selected_family'),recomputed_selection=info.get('selected_family'),
                        locals_at_production_lines=audit),indent=2)+'\n')
                else:
                    _,info=kernel.obstruction_arcs(state,ref,arm,preview,now,ctx)
                published=reported.get('external_gaps_m')
                err=max(abs(np.asarray(batch['full'])-published)) if published is not None and 'full' in batch else None
                findings.append(dict(t=r.clock(t),state=status['state'],action=status.get('selection'),side=status.get('selected_family'),seq=seq,
                                     pose=state[:5].tolist(),snapshot_age=now-field.header[18],
                                     reported_valid=reported['valid'],reported_gap=published,maximum_gap_error_m=err,**batch))

(OUT/'clearance_replay.json').write_text(json.dumps(dict(note='First original batch only. Same robot states, curves and source snapshots; additional comparisons reuse the exact same swept geometries. Static replay retains all occupancy in the exported map, including anything already physically fused. Removing uncertainty is diagnostic, never an executable policy. No later delivery modeled.',skipped=dict(skipped),rows=findings),indent=2)+'\n')
for decision in ('all','braking_for_new_obstacle_scan','command_hold_or_braking_rejected_by_latest_state_or_map'):
 subset=[x for x in findings if (decision=='all' or x['state']==decision) and x['maximum_gap_error_m'] is not None and x['maximum_gap_error_m']<=.01]
 print(decision,'matched',len(subset),'all lateral initially unsafe',sum(max(x['full'][1:7])<0 for x in subset),flush=True)
print('rows',len(findings),'checkable',sum(x['maximum_gap_error_m'] is not None for x in findings),flush=True)

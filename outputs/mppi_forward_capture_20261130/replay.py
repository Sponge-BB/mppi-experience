"""Offline paired replay on the same measured feedback, map and native phase."""
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import argparse, datetime, json, math, os, pickle, sys, struct, time
from collections import Counter
from bisect import bisect_right
import numpy as np
import rosbag
import yaml

out = Path(__file__).resolve().parent
ws = out.parents[1]
bagdir = ws/'experiments/online_remani_validation/results/real_test_20261130-184907'
version = '20261130-202409-mppi-checked-side-cruise'
arg = argparse.ArgumentParser()
arg.add_argument('mode', choices=['prepare','before','after'])
arg.add_argument('--history', choices=['recorded','shadow'], default='recorded')
arg.add_argument('--parent-tree', type=Path, help='Verified parent source root, including src/mm_remani/scripts')
arg.add_argument('--repeat-tag', default='')
args = arg.parse_args()
scripts = ws/'src/mm_remani/scripts'
sys.path[:0] = [str(scripts),str(scripts/'mppi')]
if args.mode == 'before':
    tree = args.parent_tree or Path('/tmp/remani_forward_verified')
    if not tree.is_dir():
        builds=[p.parent for p in (ws/'rollback').glob('*-mppi-forward-gear-capture/manifest.json') if json.loads(p.read_text())['parent']==version]
        assert len(builds)==1, 'Use --parent-tree with the verified parent sources'
        tree=builds[0]/'before'
    old = tree/'src/mm_remani/scripts'
    sys.path[:0] = [str(old),str(old/'mppi')]
from active_arm_mppi import Snapshot, WholeBodyMPPI
from active_arm_model import PiperArmModel
from native_reference_adapter import NativeReferenceAdapter
from whole_body_mppi import checked_first_step, base_command, WholeBodyNode
from quadrotor_msgs.msg import PolynomialTraj

def wire(raw):
    b = raw[1]; off = 4
    for _ in range(struct.unpack_from('<I',b,0)[0]):
        off += 12+struct.unpack_from('<I',b,off)[0]
    return np.frombuffer(b,'<f8',count=struct.unpack_from('<I',b,off+4)[0],offset=off+8)
def previous(rows,t,default=None):
    return next((v for stamp,v in reversed(rows) if stamp<=t),default)
def cache(goal):
    return Path('/tmp/remani_184907_goal_%d.pkl'%goal)
def prepare(goal,idx,lo,hi):
    base,joints,curves={},{},{}
    progress,limits,cmds,status,allstatus=[],[],[],[],[]
    topics=['/mppi/status','/odom','/joint_states_single','/planning/trajectory','/cmd_vel','/planning/safety_speed_limit','/mm_controller_node/trajectory_progress']
    for i in (idx-1,idx):
        with rosbag.Bag(str(bagdir/('core_%d.bag'%i))) as bag:
            for topic,m,t in bag.read_messages(topics):
                t=t.to_sec()
                if topic.endswith('/status'):
                    clock=datetime.datetime.fromtimestamp(t).strftime('%H:%M:%S.%f')
                    if not(lo<=clock<hi):continue
                    x=json.loads(m.data);d=x['candidate_diagnostics'];a=x.get('base_obstruction_search') or d.get('base_obstruction_search') or {}
                    allstatus.append(dict(t=t,state=x['state'],selection=x.get('selection'),v=x.get('base_v'),w=x.get('base_w')))
                    if 'valid' in a:status.append((t,x,a))
                elif topic.endswith('trajectory') and m.action==1:
                    import io
                    b=io.BytesIO();m.serialize(b);curves.setdefault(m.header.stamp.to_sec(),[]).append((t,b.getvalue()))
                elif topic.endswith('progress'):progress.append((t,m.vector.x))
                elif topic.endswith('limit'):limits.append((t,float(m.data) if m.data>=0 else None))
                elif topic=='/cmd_vel':cmds.append((t,(t,(m.linear.x,m.angular.z))))
                elif topic=='/odom':
                    q=m.pose.pose.orientation;p=m.pose.pose.position
                    base[round(m.header.stamp.to_sec(),6)]=[p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),m.twist.twist.linear.x,m.twist.twist.angular.z]
                elif topic=='/joint_states_single':
                    ids=[m.name.index('joint'+str(j)) for j in range(1,7)]
                    joints[round(m.header.stamp.to_sec(),6)]=[m.position[j] for j in ids]+[m.velocity[j] for j in ids]
    fields={};selected=set();rows=[]
    for t,x,a in status:
        d=x['candidate_diagnostics'];c=d['capture_inputs']; now=d.get('plan_time',c['checked_at']);src=x.get('source_stamp') or previous(progress,now)
        def frame(c):
            seq=int(c['snapshot_header'][2])
            s=base[round(c['base_stamp'],6)]+joints[round(c['joint_stamp'],6)]
            selected.add(seq);return seq,s,c['checked_at']
        cap=previous(limits,now);delivery_cap=x.get('base_safety_speed_limit',cap)
        first=frame(c);last=frame(d['checked_inputs']) if 'checked_inputs' in d else None
        if 'measured_state' in d:first=(first[0],d['measured_state'],first[2])
        rows.append((t,x,a,now,src,first,last,cap,delivery_cap,previous(cmds,now)))
    prev=None
    def order(p):return int(p.stem.split('_')[1])
    for f in sorted(bagdir.glob('geometry_*.bag'),key=order):
        with rosbag.Bag(str(f)) as bag:
            if not bag.get_message_count() or bag.get_end_time()<rows[0][0]-8 or bag.get_start_time()>rows[-1][0]+1:continue
            for _,m,t in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
                if t.to_sec()>rows[-1][0]+1:break
                x=wire(m)
                if prev is None and not x[20]:continue
                prev=Snapshot.decode(x,prev)
                if int(x[2]) in selected:fields[int(x[2])]=prev
    assert set(fields)==selected,selected-set(fields)
    with cache(goal).open('wb') as f:pickle.dump((rows,curves,fields,allstatus),f,protocol=4)
    print(goal,len(rows),len(allstatus),len(fields),flush=True)

def run(goal):
    with cache(goal).open('rb') as f:rows,curves,fields,allstatus=pickle.load(f)
    cfg=yaml.safe_load((bagdir/'meta/end-params.yaml').read_text());p=cfg['whole_body_mppi']
    model=PiperArmModel.from_parameters(cfg['remani_planner_node']);model.lower[5]=max(-.35,model.lower[5]);model.upper[5]=min(.35,model.upper[5])
    k=WholeBodyMPPI(model,p['base_limits'],(model.lower,model.upper,p['arm_velocity'],p['arm_acceleration']),p['postures'],horizon=p['horizon'],step=1/p['rate_hz'],random_samples=p['random_samples'])
    report=[];previous_src=None;shadow=None;previous_t=-math.inf
    retry = SimpleNamespace(bounded_obstacle_stop_retry_s=p['bounded_obstacle_stop_retry_s'],
        reference=SimpleNamespace(active=True,goal_stamp=goal,native=SimpleNamespace(start=None)),
        sent_command=True,sent_navigation_goal=goal,obstacle_stop_retry=None)
    non_search=[r for r in allstatus if r['t'] not in {v[0] for v in rows} and r['v'] is not None]
    for t,x,a,now,src,first,last,cap,delivery_cap,published in rows:
        seq,state,_=first;s=np.asarray(state);d=x['candidate_diagnostics']
        obs=replace(fields[seq],hold_obstacle_endpoint_in_preview=True)
        ad=NativeReferenceAdapter(k,k,continue_observed_detour=True)
        for stamp,b in curves[src]:
            if stamp>now:continue
            m=PolynomialTraj().deserialize(b);ad.native.feed(m,stamp)
            ad.arm_pieces.extend((i.duration,np.asarray(i.data).reshape(8,8,order='F')[2:].copy()) for i in m.trajectory)
        phase=x.get('native_phase',d.get('native_phase'));scale=x.get('native_time_scale',d.get('native_time_scale'))
        _,block,end=ad._base_reference(phase,scale,s[2]);base=ad._base_samples(phase,scale,s[2],block)
        arm=ad._arm_samples(np.minimum(end,phase+scale*k.dt*np.arange(1,k.H+1)))
        if 'native_base_samples' in d:assert np.allclose(base,d['native_base_samples'],atol=2e-4),(t,src)
        if 'native_arm_reference' in d:assert np.allclose(arm,d['native_arm_reference'],atol=2e-4)
        ctx=dict(identity=(src,block),gear=ad.native.gears[block],base_obstruction=np.asarray(a['hit_xy']),base_samples=base,resume_distance=ad.resume_distance,yaw_hold_speed=ad.yaw_hold_speed,base_speed_limit=cap,detour_geometry=ad._base_samples(phase,1.,s[2],block))
        if hasattr(ad,'forward_capture_targets'):
            targets = ad.forward_capture_targets(s,block,phase,scale,base[0])
            if targets is not None:
                ctx['forward_capture_targets'] = targets
                path=ad.native.refs[block];heading=path[np.isfinite(path[:,2]),2]
                if len(heading):ctx['forward_capture_endpoint']=(*path[-1,:2],heading[-1])
        for key in ('clearance_track_id','local_track_id'):
            if key in a:ctx[key]=a[key]
        if x.get('unconfirmed_approach_slowdown',d.get('unconfirmed_approach_slowdown')):ctx['approach_speed_limit']=.5*k.limits['vmax']
        if src!=previous_src or any(previous_t<r['t']<t for r in non_search):
            k._obstruction_side=None;k.previous=None;retry.obstacle_stop_retry=None;shadow=None
        previous_t=t;retry.reference.native.start=src;retry.safety_speed_limit=cap
        previous_src=src;k.last_published_base=shadow if args.history=="shadow" and shadow else published
        # Same recorded last issued wheel command on both branches. The chosen
        # template history advances only after a strict shadow delivery.
        start=time.monotonic()
        ctx['refinement_deadline']=start+p['deadline_s']-.016
        result,info=k.plan(s,base[:,:4],arm,obs,now,tracking=ctx)
        search=info.get('base_obstruction_search') or {}
        row=dict(goal=goal,time=t,orig_state=x['state'],orig_selection=x.get('selection'),orig_v=x.get('base_v'),orig_w=x.get('base_w'),old_template=a.get('arc_template'),all_original_invalid=not any(a['valid']),all_invalid=not any(search['valid']) if 'valid' in search else None,selection=info.get('selection',info.get('mode')),template=search.get('arc_template'),forecast_s=obs.header[16],seq=seq,cap=delivery_cap,checked=None,v=None,w=None,boosted=False,gate=None,solve_ms=round((time.monotonic()-start)*1000,2))
        info['reference_status']='native_reference_ready'
        braking=WholeBodyNode.should_brake_for_new_scan(retry,result,info,obs,now)
        row['retry_brake']=braking
        row['forward_capture_active']='forward_capture_targets' in ctx
        if braking:
            result=(np.zeros((1,8)),None)
        if result is None:
            row['gate']='no_checked_plan'
        elif last is None:row['gate']='no_recorded_delivery_inputs'
        else:
            ds,feedback,dt=last;strict=fields[ds];assert not strict.hold_obstacle_endpoint_in_preview
            c=result[0][0].copy();c[:2]=base_command(c,k.limits);opts={'forecast_timing':{}} if strict.groups else {}
            if delivery_cap is not None:
                if delivery_cap<=1e-3:c[:2]=0.
                else:
                    boost=search.get('side_cruise_from_limit')==delivery_cap and info.get('selection')=='obstruction_arc' and abs(c[0])>delivery_cap
                    if boost:opts['minimum_external_gap']=2*strict.header[11]
                    upper=max(delivery_cap,k.SIDE_CRUISE_MPS) if boost else delivery_cap
                    c[0]=np.clip(c[0],-upper,upper);row['boosted']=bool(boost)
            if search.get('profile') in ('cautious_alongside','final_gear_rejoin'):
                required=3 if search['profile']=='final_gear_rejoin' or search.get('pass_gap_comparison') in ('passing_bottleneck','parallel_corridor') else 2
                opts['minimum_external_gap']=required*strict.header[11]
            try:
                assert strict.fresh(dt)
                checked_first_step(k,np.asarray(feedback),c,strict,dt,base_hit=ctx['base_obstruction'],**opts)
                row.update(gate='pass',checked=True,v=float(c[0]),w=float(c[1]))
                # Preserve reference/deadline rejections whose callback timing
                # cannot be reconstructed from the fixed-state solve.
                if x['state'] not in ('command_delivered','braking_for_new_obstacle_scan'):
                    row.update(gate=x['state'],v=None,w=None)
                else:
                    shadow=(dt,tuple(c[:2]))
                    if not braking:retry.obstacle_stop_retry=None
                if row['v'] is not None and not braking and info.get('selection')=='obstruction_arc' and 'arc_template' in search:k.note_delivered_arc(search,np.asarray(feedback),dt)
            except ValueError as e:row.update(gate=str(e),checked=False)
        report.append(row)
    (out/f'goal{goal}_{args.mode}_{args.history}{args.repeat_tag}.json').write_text(json.dumps(dict(rows=report,recorded_window=allstatus),indent=1))
    print(goal,Counter(r['gate'] for r in report),flush=True)
for goal,idx,lo,hi in [(2,3,'18:52:42','18:52:58.5'),(8,7,'18:56:10','18:56:41')]:
    if args.mode=='prepare':prepare(goal,idx,lo,hi)
    else:run(goal)

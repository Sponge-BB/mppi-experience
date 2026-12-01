"""Replay the roadside revision interruptions without ROS master or actuator I/O.

Example from the workspace root:
 python3 replay_identity.py --before 20261127-120052-before-stopped-pass-seed --after VERSION --output FILE
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, struct, sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import rosbag
import rospy

parser=argparse.ArgumentParser()
parser.add_argument('--workspace',type=Path,default=Path.cwd())
parser.add_argument('--before',default='20261127-120052-before-stopped-pass-seed')
parser.add_argument('--after',default='20261127-120543-detour-observed-pass-identity')
parser.add_argument('--output',type=Path,required=True)
opt=parser.parse_args();ws=opt.workspace.resolve()
p=ws/'outputs/real_detour_repair_20261127/validation_side'
before_tree=ws/'rollback'/opt.before/'files'
script_roots=[before_tree/'src/mm_remani/scripts',ws/'src/mm_remani/scripts']
sys.path[:0]=[str(path) for root in script_roots for path in (root/'mppi',root)]

from active_arm_mppi import Snapshot,WholeBodyMPPI
from active_arm_model import PiperArmModel
from whole_body_mppi import checked_first_step,base_command

def adapter_type(name,version):
    path=ws if version=='workspace' else ws/'rollback'/version/'files'
    fp=Path(version) if Path(version).is_file() else path/'src/mm_remani/scripts/mppi/native_reference_adapter.py'
    spec=importlib.util.spec_from_file_location(name,fp)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.NativeReferenceAdapter,hashlib.sha256(fp.read_bytes()).hexdigest()

cfg=json.loads((p/'runtime_vehicle_params.json').read_text());m=PiperArmModel.from_parameters(cfg['remani_planner_node'])
m.lower[5],m.upper[5]=max(m.lower[5],-.35),min(m.upper[5],.35);cfg=cfg['whole_body_mppi']
def kernel():
    return WholeBodyMPPI(m,cfg['base_limits'],(m.lower,m.upper,cfg['arm_velocity'],cfg['arm_acceleration']),
                         cfg['postures'],horizon=cfg['horizon'],step=1./cfg['rate_hz'],random_samples=cfg['random_samples'])
def wire(msg):
    d=msg[1];o=4
    for _ in range(struct.unpack_from('<I',d)[0]):
        o+=12+struct.unpack_from('<I',d,o)[0]
    return np.frombuffer(d,'<f8',count=struct.unpack_from('<I',d,o+4)[0],offset=o+8)
events=[y for y in map(json.loads,(p/'control_events.jsonl').open())
        if y['kind']=='mppi_full' and 1024.50<y['ros_time']<1027.71]
entry=next(e for e in events if e['data'].get('selection')=='obstruction_arc'
           and e['data']['base_obstruction_search'].get('profile') in ['alongside','cautious_alongside'])
probes=[e for e in events if e['ros_time']>entry['ros_time']]
want={int(c['snapshot_header'][2]) for e in [entry]+probes for c in [e['data']['candidate_diagnostics']['capture_inputs'],e['data']['candidate_diagnostics']['checked_inputs']]}
snap={};odom={};joints={};traj=[];progress_msgs=[];hints=[];prev=None
with rosbag.Bag(str(p/'planning.bag')) as b:
    for topic,msg,t in b.read_messages(['/sim/odom','/sim/urdf_joint_states','/planning/trajectory','/mm_controller_node/trajectory_progress','/planning/mppi_base_obstruction']):
        if t.to_sec()>1028.:break
        if topic.endswith('odom'):
            o=msg.pose.pose;q=o.orientation
            odom[round(msg.header.stamp.to_sec(),6)]=[o.position.x,o.position.y,np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),msg.twist.twist.linear.x,msg.twist.twist.angular.z]
        elif topic.endswith('joint_states'):joints[round(msg.header.stamp.to_sec(),6)]=(msg.position[:6],msg.velocity[:6])
        elif topic.endswith('trajectory_progress'):progress_msgs.append(msg)
        elif topic.endswith('base_obstruction'):hints.append((t.to_sec(),msg))
        elif msg.action==1:traj.append(msg)
    for _,msg,t in b.read_messages(['/mppi/collision_snapshot'],raw=True):
        if t.to_sec()>1028.:break
        arr=wire(msg)
        if prev is None and not arr[20]:continue
        prev=Snapshot.decode(arr,prev)
        if int(arr[2]) in want:snap[int(arr[2])]=prev
times=np.array(sorted(joints));qs=np.array([joints[t][0] for t in times]);vqs=np.gradient(qs,times,axis=0)
def inputs(ev,key):
    d=ev['candidate_diagnostics'][key];bt=round(d['base_stamp'],6);jt=round(d['joint_stamp'],6)
    q,v=joints[jt]
    return np.r_[odom[bt],q,v if len(v)==6 else vqs[np.searchsorted(times,jt)]],d['checked_at'],snap[int(d['snapshot_header'][2])]
def progress(a,t,phase,scale,offset=0.):
    msg=SimpleNamespace(vector=SimpleNamespace(x=a.native.start,y=phase,z=scale),
                        header=SimpleNamespace(stamp=rospy.Time.from_sec(t+offset)))
    return a.feed_progress(msg,t)

rows=[];sha={}
for name,version in [('before',opt.before),('after',opt.after)]:
    factory,sha[name]=adapter_type('adapter_'+name,version)
    k=kernel();a=factory(k,k,continue_observed_detour=True);a.active=True;a.goal_stamp=1003.664999999;a.revision=14
    for mm in traj:
        a.native.feed(mm,mm.header.stamp.to_sec())
        a.arm_pieces.extend((piece.duration,np.asarray(piece.data).reshape((8,8),order='F')[2:]) for piece in mm.trajectory)
    en=entry['data'];es,et,ef=inputs(en,'checked_inputs')
    progress_cursor=0;hint_cursor=0
    def update_sources(now):
        global progress_cursor,hint_cursor
        while progress_cursor<len(progress_msgs) and progress_msgs[progress_cursor].header.stamp.to_sec()<=now:
            msg=progress_msgs[progress_cursor];progress_cursor+=1
            a.feed_progress(msg,msg.header.stamp.to_sec())
        while hint_cursor<len(hints) and hints[hint_cursor][0]<=now:
            at,msg=hints[hint_cursor];hint_cursor+=1;a.feed_base_obstruction(msg,at)
    update_sources(et)
    a.mark_detour_delivered(et,ef,es,'left',1)
    for ev in probes:
        e=ev['data'];dg=e['candidate_diagnostics'];x,t,s=inputs(e,'capture_inputs')
        phase=e.get('native_phase',dg.get('native_phase'));scale=e.get('native_time_scale',dg.get('native_time_scale'))
        update_sources(t)
        if phase is None:continue
        if e['state']=='reference_changed_during_plan':
            # Bag logs the invalidation but not the subscriber callback's wall
            # time. Exercise the documented progress-error/recovery path with
            # an out-of-skew stamp on the SAME native polynomial. Never replay
            # a control from a rejected cycle. Fresh feedback is required next.
            assert progress(a,t,phase,scale,.02)=='invalid'
            assert a.pass_guidance_at(t,s,x) is None
            continue
        guidance=a.pass_guidance_at(t,s,x);ck,tc,ss=inputs(e,'checked_inputs')
        row=dict(version=name,cycle=ev['ros_time'],recorded_selection=e.get('selection'),recorded_side=e.get('selected_family'),
                 recorded_vw=[e.get('base_v'),e.get('base_w')],recorded_guidance=e.get('pass_guidance'),
                 capture_pose=x[:3].tolist(),entry=es[:2].tolist(),guidance=guidance,latest_geometry=None,issued_geometry=None)
        if guidance:
            a.clock=lambda: t
            a.base_speed_limit=e.get('base_safety_speed_limit')
            result,info=a.plan(x,None,None,replace(s,hold_obstacle_endpoint_in_preview=True),t)
            row['issued_geometry']=info.get('selection')
            if result is not None and info.get('selection')=='detour_rejoin':
                u=result[0][0].copy();u[:2]=base_command(u,k.limits);vmax=e.get('base_safety_speed_limit')
                if vmax is not None:u[0]=np.clip(u[0],-vmax,vmax)
                row['proposed_vw']=u[:2].tolist()
                update_sources(tc)
                live=a.pass_guidance_at(tc,ss,ck)
                latest_hit=a.detour_hit(tc,ss,ck)
                row['latest_direct_obstruction_xy']=None if latest_hit is None else list(latest_hit)
                row['fresh_guidance_consistent']=bool(live and live['stage']==guidance['stage'] and live['track_id']==guidance['track_id'] and np.linalg.norm(np.subtract(live['target'],guidance['target']))<=2*ss.header[11])
                try:
                    pred=checked_first_step(k,ck,u,ss,tc,latest_hit,forecast_timing={})
                    row['latest_geometry']='pass' if max(abs(pred[5:11]-ck[5:11]))<=.03 else 'arm_lead'
                except ValueError as ex:row['latest_geometry']=str(ex)
        if ev['ros_time']>=1025.5:
            rows.append(row)
for name in ['before','after']:
 v=[r for r in rows if r['version']==name]
 print(name,len(v),'guidance',sum(r['guidance'] is not None for r in v),'validated',sum(r['latest_geometry']=='pass' and r.get('fresh_guidance_consistent',False) for r in v))
 for r in v:
    print(round(r['cycle'],2),r['recorded_side'],r['recorded_vw'],r.get('proposed_vw'),r['latest_geometry'])
opt.output.write_text(json.dumps(dict(versions={'before':opt.before,'after':opt.after},adapter_sha256=sha,
    shared_replay_kernel_version=opt.before,shared_kernel_sha256={
        str(file.relative_to(before_tree)):hashlib.sha256(file.read_bytes()).hexdigest()
        for file in [script_roots[0]/'whole_body_mppi.py',script_roots[0]/'mppi/active_arm_mppi.py']},
    sources={str((p/item).relative_to(ws)):hashlib.sha256((p/item).read_bytes()).hexdigest()
              for item in ['control_events.jsonl','runtime_vehicle_params.json','planning.bag']},
    method='Use the validation_side bag recorded maps, base and arm states, native polynomial, real same-route progress and the most recently delivered left corridor entry (1024.555). At the logged revision loss on the same intact geometry, inject out-of-skew progress to exercise rejection and only re-enable fresh feedback. Compare actual guidance and the latest-state/lease/full braking geometry only, not closed-loop outcome or live timing. Source samples whose recorded progress did not define a native phase are excluded.',
    rows=rows),indent=2)+'\n')

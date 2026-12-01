"""Replay the measured forward-gear route in accepted_center_1 at its late return interruption.

Example from the workspace root:
 python3 replay_diagonal.py --before 20261127-124119-detour-confirmed-entry --after VERSION --output FILE
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import rosbag
import rospy
from scipy.spatial import cKDTree

parser=argparse.ArgumentParser()
parser.add_argument('--workspace',type=Path,default=Path.cwd())
parser.add_argument('--before',default='20261127-123437-detour-verified-rejoin-gate')
parser.add_argument('--after',required=True)
parser.add_argument('--output',type=Path,required=True)
opt=parser.parse_args()
ws=opt.workspace.resolve()
p=ws/'outputs/real_detour_repair_20261127/accepted_center_1'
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
events=[e for e in map(json.loads,(p/'control_events.jsonl').open())
        if e['kind']=='mppi_full' and 1084.01<e['ros_time']<1095.1]
entry=next(e for e in events if e['data'].get('selection')=='obstruction_arc'
           and e['data']['base_obstruction_search'].get('profile') in ('alongside','cautious_alongside'))
probes=[e for e in events if e['ros_time']>entry['ros_time']]
want={int(c['snapshot_header'][2]) for e in [entry]+probes for c in [e['data']['candidate_diagnostics']['capture_inputs'],e['data']['candidate_diagnostics']['checked_inputs']]}
snap={};odom={};joints={};traj=[];progress_msgs=[];hints=[];prev=None
with rosbag.Bag(str(p/'planning.bag')) as b:
    for topic,msg,t in b.read_messages(['/sim/odom','/sim/urdf_joint_states','/planning/trajectory','/mm_controller_node/trajectory_progress','/planning/mppi_base_obstruction']):
        if t.to_sec()>1095.3:
            break
        if topic.endswith('odom'):
            o=msg.pose.pose;q=o.orientation
            odom[round(msg.header.stamp.to_sec(),6)]=[o.position.x,o.position.y,np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),msg.twist.twist.linear.x,msg.twist.twist.angular.z]
        elif topic.endswith('joint_states'):joints[round(msg.header.stamp.to_sec(),6)]=(msg.position[:6],msg.velocity[:6])
        elif topic.endswith('trajectory_progress'):progress_msgs.append(msg)
        elif topic.endswith('base_obstruction'):hints.append((t.to_sec(),msg))
        elif msg.action==1 and msg.header.stamp.to_sec()>1070:traj.append(msg)
    for _,msg,t in b.read_messages(['/mppi/collision_snapshot'],raw=True):
        if t.to_sec()>1095.3:
            break
        arr=wire(msg)
        if prev is None and not arr[20]:
            continue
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




def run(version):
    factory,sha=adapter_type('rejoin_adapter_'+str(len(versions)),version)
    k=kernel();a=factory(k,k,continue_observed_detour=True);a.active=True;a.goal_stamp=1002.;a.revision=12
    for mm in traj:
        a.native.feed(mm,mm.header.stamp.to_sec())
        a.arm_pieces.extend((piece.duration,np.asarray(piece.data).reshape((8,8),order='F')[2:]) for piece in mm.trajectory)
    ec=entry['data'];es,et,ef=inputs(ec,'checked_inputs')
    pi=hi=0
    def sources(now):
        nonlocal pi,hi
        while pi<len(progress_msgs) and progress_msgs[pi].header.stamp.to_sec()<=now:
            msg=progress_msgs[pi];pi+=1;a.feed_progress(msg,msg.header.stamp.to_sec())
        while hi<len(hints) and hints[hi][0]<=now:
            at,msg=hints[hi];hi+=1;a.feed_base_obstruction(msg,at)
    def delivered(tc,ss,ck,guidance):
        if hasattr(a,'mark_pass_stage_delivered'):
            a.mark_pass_stage_delivered(tc,ss,ck,guidance)
    sources(et);a.mark_detour_delivered(et,ef,es,'right',1)
    out=[];negatives={}; anchor_errors=[]
    for ev in probes:
        e=ev['data'];dg=e['candidate_diagnostics'];x,t,s=inputs(e,'capture_inputs');y,tc,sc=inputs(e,'checked_inputs')
        phase=e.get('native_phase',dg.get('native_phase'));scale=e.get('native_time_scale',dg.get('native_time_scale'))
        sources(t)
        if phase is None:continue
        if e['state']=='reference_changed_during_plan' and ev['ros_time']<1092.5:continue
        if e['state']=='reference_changed_during_plan':
            assert progress(a,t,phase,scale,.02)=='invalid'
            assert a.pass_guidance_at(t,s,x) is None
            continue
        if e.get('selection')=='obstruction_arc' and (e.get('base_obstruction_search') or {}).get('profile') in ('alongside','cautious_alongside'):
            sources(tc);a.mark_detour_delivered(tc,sc,y,'right',1)
            continue
        if ev['ros_time']<1092.6:
            g=a.pass_guidance_at(t,s,x)
            sources(tc);fresh=a.pass_guidance_at(tc,sc,y)
            issued=e.get('pass_guidance') or {}
            if issued and e['state']=='command_delivered':
                # The time of each callback inside MPPI is unavailable. Its
                # actual delivered geometry and current inputs are recorded.
                assert fresh is not None and g is not None
                assert fresh['stage']==issued['stage']==g['stage']
                anchor_errors.append(np.linalg.norm(np.subtract(fresh['target'],issued['target'])))
                assert anchor_errors[-1]<=2.*s.header[11]
                delivered(tc,sc,y,issued)
            continue
        if not negatives:
            unknown=s.header.copy();unknown[19]=0.
            velocity,tree=s.groups[0];cloud=tree.data.copy();cloud[:,:2]+=x[:2]-np.mean(cloud[:,:2],axis=0)
            cases={'occluded':replace(s,track_ids=(),groups=[],stationary_since={}),
                   'moving':replace(s,groups=[(np.array([.25,0.,0.]),tree)],stationary_since={}),
                   'inside_footprint':replace(s,groups=[(velocity,cKDTree(cloud))]),
                   'changed_id':replace(s,track_ids=(7,)), 'invalid_dynamic':replace(s,header=unknown),'original':s}
            memo=a.delivered_pass
            for label,field in cases.items():
                a.delivered_pass=dict(memo) if memo is not None else None
                gg=a.pass_guidance_at(t,field,x)
                negatives[label]=(gg or {}).get('stage')
            a.delivered_pass=memo
        a.clock=lambda:t
        a.base_speed_limit=e.get('base_safety_speed_limit')
        result,info=a.plan(x,None,None,replace(s,hold_obstacle_endpoint_in_preview=True),t)
        guidance=info.get('pass_guidance') or {}
        row=dict(t=ev['ros_time'],capture=t,checked_at=tc,recorded=[e.get('mode'),e.get('base_v'),e.get('base_w')],
                 proposed_stage=guidance.get('stage'),selection=info.get('selection'),candidate_count=info.get('candidates'),
                 feasible=info.get('feasible'),latest_pose=y[:5].tolist(),capture_seq=s.header[2],latest_seq=sc.header[2],
                 stationary=s.confirmed_single_stationary_track(1),recorded_scan=s.header[18])
        if guidance and result is not None and info.get('selection')=='detour_rejoin':
            u=result[0][0].copy();u[:2]=base_command(u,k.limits)
            if a.base_speed_limit is not None:u[0]=np.clip(u[0],-a.base_speed_limit,a.base_speed_limit)
            row['proposed_vw']=u[:2].tolist()
            try:
                z=checked_first_step(k,x,u,s,t,a.detour_hit(t,s,x),forecast_timing={})
                assert max(abs(z[5:11]-x[5:11]))<=.03
                sources(tc)
                live=a.pass_guidance_at(tc,sc,y)
                assert live and live['stage']==guidance['stage'] and live['track_id']==guidance['track_id']
                assert np.linalg.norm(np.subtract(live['target'],guidance['target']))<=2*sc.header[11]
                z=checked_first_step(k,y,u,sc,tc,a.detour_hit(tc,sc,y),forecast_timing={})
                assert max(abs(z[5:11]-y[5:11]))<=.03
                row['geometry']='passed'
                if abs(u[0])>.001 or abs(u[1])>.001:delivered(tc,sc,y,live)
            except (ValueError,AssertionError) as ex:row['geometry']='rejected '+str(ex)
        out.append(row)
    return dict(version=version,adapter_sha256=sha,rows=out,adverse_at_first_loss=negatives,issued_target_count=len(anchor_errors),largest_prior_target_reconstruction_error_m=float(max(anchor_errors)))

versions={}
for label,version in [('before',opt.before),('after',opt.after)]:
    result=run(version);versions[label]=result
    print(label,version,'frames',len(result['rows']),'dual_check',sum(r.get('geometry')=='passed' for r in result['rows']),result['adverse_at_first_loss'])
    for row in result['rows']:
        print(round(row['t'],3),row['proposed_stage'],row.get('proposed_vw'),row.get('geometry'))
opt.output.write_text(json.dumps(dict(versions=versions,
    common_kernel_version=opt.before,
    method='Fixed-state original bag counterfactual with real maps, states, commands and control progress. Earlier certificates come exclusively from recorded successful guidance stages agreeing with the reconstructed stage. A transient progress invalidation is represented by a future stamp at the logged revision interruption. After initial loss, carry a proposed certificate forward only if both source and latest state full lease/brake checks and fresh target consistency pass. This is neither a closed-loop run nor a measurement of deadline latency.',
    source_sha256={str((p/f).relative_to(ws)):hashlib.sha256((p/f).read_bytes()).hexdigest()
            for f in ['planning.bag','control_events.jsonl','runtime_vehicle_params.json']}),indent=2,default=float)+'\n')

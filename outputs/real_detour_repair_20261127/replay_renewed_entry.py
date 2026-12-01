"""Replay a fresh, actually delivered alongside command at a progress interruption in the recorded center trial."""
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
        if e['kind']=='mppi_full' and 1027.<e['ros_time']<1052.7]
entry=next(e for e in events if e['data'].get('selection')=='obstruction_arc'
           and e['data']['base_obstruction_search'].get('profile') in ('alongside','cautious_alongside'))
probes=[e for e in events if e['ros_time']>entry['ros_time']]
want={int(c['snapshot_header'][2]) for e in [entry]+probes for k,c in (e['data'].get('candidate_diagnostics') or {}).items() if k in ('capture_inputs','checked_inputs') and c}
snap={};odom={};joints={};traj=[];progress_msgs=[];hints=[];prev=None
with rosbag.Bag(str(p/'planning.bag')) as b:
    for topic,msg,t in b.read_messages(['/sim/odom','/sim/urdf_joint_states','/planning/trajectory','/mm_controller_node/trajectory_progress','/planning/mppi_base_obstruction']):
        if t.to_sec()>1060.:
            break
        if topic.endswith('odom'):
            o=msg.pose.pose;q=o.orientation
            odom[round(msg.header.stamp.to_sec(),6)]=[o.position.x,o.position.y,np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),msg.twist.twist.linear.x,msg.twist.twist.angular.z]
        elif topic.endswith('joint_states'):joints[round(msg.header.stamp.to_sec(),6)]=(msg.position[:6],msg.velocity[:6])
        elif topic.endswith('trajectory_progress'):progress_msgs.append(msg)
        elif topic.endswith('base_obstruction'):hints.append((t.to_sec(),msg))
        elif msg.action==1 and not traj:traj.append(msg)
    for _,msg,t in b.read_messages(['/mppi/collision_snapshot'],raw=True):
        if t.to_sec()>1060.:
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




factory,sha=adapter_type('diag',opt.after);k=kernel();a=factory(k,k,continue_observed_detour=True);a.active=True;a.goal_stamp=1002.;a.revision=12
for mm in traj:
 a.native.feed(mm,mm.header.stamp.to_sec());a.arm_pieces.extend((piece.duration,np.asarray(piece.data).reshape((8,8),order='F')[2:]) for piece in mm.trajectory)
pi=hi=0
def sources(now):
 global pi,hi
 while pi<len(progress_msgs) and progress_msgs[pi].header.stamp.to_sec()<=now:
  msg=progress_msgs[pi];pi+=1;a.feed_progress(msg,msg.header.stamp.to_sec())
 while hi<len(hints) and hints[hi][0]<=now:
  at,msg=hints[hi];hi+=1;a.feed_base_obstruction(msg,at)
lastline=loc=None
def tr(frame,event,arg):
 global lastline,loc
 if frame.f_code.co_name!='pass_guidance_at':return None
 if event=='return':
  lastline=frame.f_lineno;loc=frame.f_locals.copy()
 return tr
def guide(now,ss,x):
 sys.settrace(tr);g=a.pass_guidance_at(now,ss,x);sys.settrace(None)
 return g, lastline, {k:round(float(v),3) for k,v in loc.items() if k in ('gap','rear_separation','scan','old_scan','front','rear','resolution')}, None if a.delivered_pass is None else a.delivered_pass['entry'].round(2)
entry=next(e for e in probes if abs(e['ros_time']-1031.8)<1e-5);probes=[e for e in probes if e['ros_time']>1031.8];rows=[]; matches=[]; proof={};s0,t0,f0=inputs(entry['data'],'checked_inputs');sources(t0);a.mark_detour_delivered(t0,f0,s0,'right',1)
for e in probes:
 d=e['data'];dg=d.get('candidate_diagnostics') or {}
 if not dg.get('capture_inputs') or not dg.get('checked_inputs'):continue
 x,t,s=inputs(d,'capture_inputs');y,tc,sc=inputs(d,'checked_inputs');phase=d.get('native_phase',dg.get('native_phase'));scale=d.get('native_time_scale',dg.get('native_time_scale'))
 sources(t)
 if phase is None:continue
 if d['state']=='reference_changed_during_plan' and e['ros_time']>1044.85:
  progress(a,t,phase,scale,.02)
  continue
 g,left,locs,anc=guide(t,s,x)
 if 1044.3<e['ros_time']<1044.9 and g and d.get('pass_guidance'):
  matches.append(float(np.linalg.norm(np.asarray(g['target'])-d['pass_guidance']['target'])))
 if 1045.24<e['ros_time']<1052.23 and d['state'] not in ('reference_changed_before_delivery','reference_changed_during_plan'):
  a.clock=lambda:t;a.base_speed_limit=d.get('base_safety_speed_limit')
  r,info=a.plan(x,None,None,replace(s,hold_obstacle_endpoint_in_preview=True),t);gg=info.get('pass_guidance') or {};flag=None;u=None
  if r is not None and info.get('selection')=='detour_rejoin':
   u=r[0][0].copy();u[:2]=base_command(u,k.limits)
   if a.base_speed_limit is not None:u[0]=np.clip(u[0],-a.base_speed_limit,a.base_speed_limit)
   try:
    z=checked_first_step(k,x,u,s,t,a.detour_hit(t,s,x),forecast_timing={})
    assert max(abs(z[5:11]-x[5:11]))<=.03, 'capture arm lead'
    sources(tc)
    g2=guide(tc,sc,y)[0]
    assert g2 and g2['stage']==gg['stage'] and g2['track_id']==gg['track_id'], 'latest stage/track differs'
    assert np.linalg.norm(np.asarray(g2['target'])-gg['target'])<=2*sc.header[11], 'latest target differs'
    z=checked_first_step(k,y,u,sc,tc,a.detour_hit(tc,sc,y),forecast_timing={})
    assert max(abs(z[5:11]-y[5:11]))<=.03, 'latest arm lead'
    flag='pass'
    if abs(u[0])+abs(u[1])>1e-6:a.mark_pass_stage_delivered(tc,sc,y,g2)
   except (ValueError,AssertionError) as exc:flag='failed '+repr(exc)
  rows.append(dict(stamp=e['ros_time'],stage=gg.get('stage'),command=u[:2].tolist() if u is not None else None,geometry=flag,decision_line=left,observations=locs))
  continue
 sources(tc)
 if d['state']=='reference_changed_before_delivery' and e['ros_time']>1044.85:
  progress(a,tc,phase,scale,.02);continue
 live=guide(tc,sc,y)[0]
 selection=d.get('selection');issued=(d.get('pass_guidance') or {}).get('stage')
 if d['state']=='command_delivered' and selection=='obstruction_arc' and (d.get('base_obstruction_search') or {}).get('profile') in ('alongside','cautious_alongside'):
  old=dict(a.delivered_pass) if a.delivered_pass is not None else None
  a.mark_detour_delivered(tc,sc,y,d['selected_family'],1)
  if 1045.15<e['ros_time']<1045.19:
   now=a.delivered_pass; os,ot,pg,opos=old['observation']; tree=sc.groups[0][1]
   proof=dict(same_curve=old['curve']==now['curve'],same_block_track_side=old['identity'][1:]==now['identity'][1:],
              stationary=sc.confirmed_single_stationary_track(1),same_surface=sc._same_observed_surface(ot,tree,sc.header[11]) or sc._same_visible_face(ot,tree,sc.header[11]),
              scan_interval_s=sc.header[18]-os,measurement_travel_m=np.linalg.norm(y[:2]-opos),
              allowed_travel_m=a.navigation.limits['vmax']*(sc.header[18]-os)+sc.header[11],
              phase_before=old['progress'][1],phase_after=now['progress'][1],entry_before=old['entry'].tolist(),entry_after=now['entry'].tolist())
 if d['state']=='command_delivered' and selection=='detour_rejoin' and live and issued==live['stage']:
  a.mark_pass_stage_delivered(tc,sc,y,live)

result={'adapter':opt.after,'sha256':sha,'run':p.name,'entry_source_time':entry['ros_time'],'delivered_target_reconstruction_error_m':matches,
        'renewal_proof':proof,'rows':rows,'strict_geometry_pass':sum(row['geometry']=='pass' for row in rows),
        'method':'Frozen measured base/arm poses and capture/latest maps, exact issued pre-interruption parallel target and intake point, same native reference. Revision-only input invalidations are represented by a skewed progress sample at recorded interruptions. Each proposed command must pass full candidate evaluation, first-command and braking geometry at both snapshots, arm target lead, and fresh pass-target agreement. Only checked new commands update rejoin memory. This does not simulate different future vehicle motions.'}
assert len(matches)==4 and max(matches)<1e-8
opt.output.write_text(json.dumps(result,indent=2,default=float)+'\n')
print(opt.after,'valid',result['strict_geometry_pass'],'of',len(rows),'pre_errors',matches,proof)

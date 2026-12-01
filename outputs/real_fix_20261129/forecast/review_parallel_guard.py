"""Check the proposed trailing-person gate against a captured first native gear, one frame at a time."""
import argparse, bisect, collections, json, math, sys
from pathlib import Path
from types import SimpleNamespace
import genpy,rosbag
import numpy as np
ws=Path.cwd()
parser=argparse.ArgumentParser()
parser.add_argument('run',type=Path)
parser.add_argument('output',type=Path)
a=parser.parse_args()
sys.path.insert(0,str(ws/'src/mm_remani/scripts/mppi'))
from active_arm_model import PiperArmModel
from active_arm_mppi import Snapshot,SnapshotCacheMiss
from native_reference_adapter import NativeReferenceAdapter
def possible_new_stop(state, sample, field, now, actions, path, side, track, require_forward):
    if (not field.fresh(now) or field.header[28] != 1 or field.header[19] != 1
            or field.track_ids != (track,) or len(field.groups) != 1 or not np.any(abs(actions[0,:2])>1e-6)):
        return False
    cell=field.header[11]
    axis=ad.native.gears[0]*np.array([np.cos(sample[2]),np.sin(sample[2])])
    forward=np.array([np.cos(state[2]),np.sin(state[2])])
    left=np.array([-forward[1],forward[0]])
    body=model.fixed_spheres
    rear=np.min(body[:,0]*(forward@axis)+body[:,1]*(left@axis)-body[:,3])
    if (state[:2]-sample[:2])@axis+rear<=ad.resume_distance:
        return False
    points=field.groups[0][1].data[:,:2]
    along=(points-state[:2])@axis
    if along.max()>=-cell or ((points-sample[:2])@axis).min()<=cell:
        return False
    normal=np.array([-axis[1],axis[0]])*(1. if side=='left' else -1.)
    lateral=body[:,0]*(forward@normal)+body[:,1]*(left@normal)-body[:,3]
    if rear-along.max()<=cell and lateral.min()-((points-state[:2])@normal).max()<=2.*cell:
        return False
    progress=(path-state[:2])@axis
    if require_forward:
        return bool(progress[-1]<.5*cell or progress.min()<-.5*cell)
    return bool(progress[-1]<-.5*cell)

run=a.run
cfg=json.loads((run/'runtime_vehicle_params.json').read_text());model=PiperArmModel.from_parameters(cfg['remani_planner_node'])
k=SimpleNamespace(model=model,H=20,dt=.15,previous=None)
ad=NativeReferenceAdapter(k,k,continue_observed_detour=True)
e=[json.loads(l) for l in (run/'control_events.jsonl').open() if l.endswith('\n')]
all_delivered=[x['data'] for x in e if x['kind']=='mppi_full' and x['data']['state']=='command_delivered']
tail_count=sum((x.get('pass_guidance') or {}).get('stage')=='pass_tail' for x in all_delivered)
if not tail_count:
    a.output.write_text(json.dumps(dict(run=str(run),delivered=len(all_delivered),delivered_pass_tail=0,
            require_forward_extra_requests=0,retrograde_only_extra_requests=0),indent=2)+'\n')
    print('No pass_tail delivery in the entire run. Neither proposed extension can change a command.')
    sys.exit(0)
native=[x for x in e if x['kind']=='native_trajectory']
end=native[1]['ros_time'] if len(native)>1 else 1000.+json.load((run/'result.json').open())['simulated_s']
u=[(x['ros_time'],x['data']) for x in e if x['kind']=='mppi_full'
   and x['ros_time']<end and x['data']['state']=='command_delivered']
counts=[collections.Counter(),collections.Counter()]
first=[[],[]];pose={};paths={}
parallel=None
with rosbag.Bag(str(run/'planning.bag')) as bag:
 for topic,msg,t in bag.read_messages(['/sim/navigation_goal','/planning/trajectory','/sim/odom','/mppi/predicted_base'],end_time=genpy.Time.from_sec(end)):
  if topic=='/sim/navigation_goal':ad.feed_goal(msg,t.to_sec())
  elif topic=='/planning/trajectory':
   if not ad.native.refs:ad.feed_trajectory(msg,t.to_sec())
  elif topic=='/sim/odom':
   p,q=msg.pose.pose.position,msg.pose.pose.orientation
   pose[round(msg.header.stamp.to_sec(),6)]=np.array([p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))])
  elif msg.poses:paths[round(msg.header.stamp.to_sec(),6)]=np.array([[p.pose.position.x,p.pose.position.y] for p in msg.poses])
 axis=np.asarray([1.,0.]);curve=ad._pass_curve_key(0);field=None;hist={};needed=set()
 for t,d in u:
  diag=d['candidate_diagnostics'];h=diag.get('capture_inputs',{}).get('snapshot_header')
  if not h or not d.get('native_phase') or d['native_time_scale']!=0.:continue
  needed.add(int(h[2]));needed.add(int(diag['checked_inputs']['snapshot_header'][2]))
 for topic,raw,t in bag.read_messages(['/mppi/collision_snapshot'],raw=True,end_time=genpy.Time.from_sec(end)):
  try:field=Snapshot.decode(np.frombuffer(raw[1],'<f8',offset=12),field)
  except SnapshotCacheMiss:field=None;continue
  seq=int(field.header[2])
  if seq in needed:
   # The geometric guard only needs the header, points and stationary evidence.
   # Dropping the ESDF here keeps the memory independent of scenario duration.
   from dataclasses import replace
   hist[seq]=replace(field,distance=np.zeros((0,0,0)))
pkey=np.asarray(sorted(paths))
for t,d in u:
 diag=d['candidate_diagnostics'];cap=diag.get('capture_inputs',{});h=cap.get('snapshot_header')
 if not h or not d.get('native_phase') or d['native_time_scale']!=0.:continue
 phase=d['native_phase'];z=pose.get(round(cap['base_stamp'],6));f=hist.get(int(h[2]));g=d.get('pass_guidance') or {}
 if f is None or z is None:continue
 if g.get('stage')=='pass_tail':
  last=hist[int(diag['checked_inputs']['snapshot_header'][2])];track=g['track_id']
  if last.confirmed_single_stationary_track(track) and abs(d['base_v'])+abs(d['base_w'])>1e-6:
   parallel=(curve,phase,track,g['side'])
 if parallel is None or parallel[:2]!=(curve,phase):continue
 selection=d.get('selection')
 if selection in ('detour_rejoin','obstruction_arc','obstruction_retreat','obstruction_yield'):
  for counter in counts:counter['preserve_local_avoidance_or_yield']+=1
  continue
 stamp=cap['checked_at'];idx=np.argmin(abs(pkey-stamp));key=pkey[idx]
 if abs(key-stamp)>.015:
  for counter in counts:counter['missing_selected_path']+=1
  continue
 actions=np.asarray([[d['base_v'],d['base_w']]])
 states=paths[key];sample=ad._base_samples(phase,0.,z[2],0)[0]
 for index,require_forward in enumerate([True,False]):
  block=possible_new_stop(z,sample,f,stamp,actions,states,parallel[3],parallel[2],require_forward)
  counts[index]['request_new_route' if block else 'preserve_generic']+=1
  if block and len(first[index])<6:
   first[index].append(dict(ros_time=t,state=z.tolist(),reference=sample[:2].tolist(),cmd=actions[0].tolist(),
                      delta_xy=(states[-1]-states[0]).tolist(),selected_plan_stamp_offset=key-stamp))
report=dict(run=str(run),whole_run_pass_tail_deliveries=tail_count,first_native_route_ends_at=end,
    require_forward_half_cell=dict(counts=counts[0],first=first[0]),
    only_net_retreat_half_cell=dict(counts=counts[1],first=first[1]),
    method='Only compares the first native curve. In the two center cases all pass_tail deliveries occurred on it; later curves have no eligible input. Compares individual recorded accepted commands, with no closed-loop claim.')
a.output.write_text(json.dumps(report,indent=2)+'\n')
print([dict(c) for c in counts])

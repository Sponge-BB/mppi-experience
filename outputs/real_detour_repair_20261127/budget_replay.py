from pathlib import Path
import sys,struct,time,datetime,json,pickle
from dataclasses import replace
r=Path('/home/h/remani_ws'); test=Path(__file__).resolve().parent; core=r/'src/mm_remani/scripts'
sys.path[:0]=[str(core),str(core/'mppi')]
import numpy as np,rosbag,yaml
from active_arm_mppi import Snapshot,WholeBodyMPPI
from active_arm_model import PiperArmModel
from native_reference import NativeReference
from native_reference_adapter import NativeReferenceAdapter
from whole_body_mppi import base_command,checked_first_step
from genpy import Time
run=r/'experiments/online_remani_validation/results/real_test_20261127-091736';params=yaml.safe_load((run/'meta/end-params.yaml').read_text());cfg=params['whole_body_mppi']
model=PiperArmModel.from_parameters(params['remani_planner_node']);model.lower[5],model.upper[5]=max(-.35,model.lower[5]),min(.35,model.upper[5])
def make():
 return WholeBodyMPPI(model,cfg['base_limits'],(model.lower,model.upper,cfg['arm_velocity'],cfg['arm_acceleration']),cfg['postures'],horizon=cfg['horizon'],step=1./cfg['rate_hz'],random_samples=cfg['random_samples'])
def stamp(row):return datetime.datetime.fromtimestamp(row['_t']).strftime('%H:%M:%S.%f')[:-3]
raw=[]
with rosbag.Bag(str(run/'core_8.bag')) as data:
 for _,msg,t in data.read_messages(['/mppi/status']):
  x=json.loads(msg.data);x['_t']=t.to_sec();raw.append(x)
selected={int(x['candidate_diagnostics']['snapshot_header'][2]):x for x in raw if '09:26:27.000'<=stamp(x)<='09:26:27.330' and x['state']=='planning_deadline_exceeded'}
lo=min(x['_t'] for x in selected.values())-4.;hi=max(x['_t'] for x in selected.values())+.1
def wire(message):
 d=message[1];o=4
 for _ in range(struct.unpack_from('<I',d)[0]):o+=12+struct.unpack_from('<I',d,o)[0]
 return np.frombuffer(d,'<f8',count=struct.unpack_from('<I',d,o+4)[0],offset=o+8)
def inputs():
 snapshots={}; prev=None
 with rosbag.Bag(str(run/'geometry_8.bag')) as b:
  for _,m,T in b.read_messages(['/mppi/collision_snapshot'],start_time=Time.from_sec(lo),end_time=Time.from_sec(hi),raw=True):
   w=wire(m)
   if prev is None and not w[20]:continue
   prev=Snapshot.decode(w,prev)
   if int(w[2]) in selected:snapshots[int(w[2])]=prev
 assert set(snapshots)==set(selected)
 limits=[]; route=NativeReference()
 with rosbag.Bag(str(run/'core_8.bag')) as b:
  for n,m,t in b.read_messages(['/planning/trajectory','/planning/safety_speed_limit'],end_time=Time.from_sec(hi)):
   if n.endswith('trajectory'):route.feed(m,t.to_sec())
   else:limits.append([t.to_sec(),m.data])
 return snapshots,route,limits
snaps,route,limits=inputs()
out=[]
for seq,x in selected.items():
 d=x['candidate_diagnostics']; st,ref,arm=map(np.asarray,[d['measured_state'],d['native_base_samples'],d['native_arm_reference']]);strict=snaps[seq]; f=replace(strict,hold_obstacle_endpoint_in_preview=True)
 adapter=NativeReferenceAdapter(make(),continue_observed_detour=True);adapter.native=route
 geom=adapter._base_samples(d['native_phase'],1.,st[2],d['native_gear_block'])
 assert np.max(abs(ref-adapter._base_samples(d['native_phase'],d['native_time_scale'],st[2],d['native_gear_block'])))<1e-5
 cap=next(v for t,v in reversed(limits) if t<=d['plan_time']); cap=cap if cap>=0 else None
 hit=np.asarray(d['base_obstruction_search']['hit_xy'])
 ctx=dict(gear=d['native_gear'],identity=d['reference_revision'],base_samples=ref,resume_distance=d['native_base_resume_distance'],yaw_hold_speed=d['native_yaw_hold_speed'],base_speed_limit=cap,detour_geometry=geom,local_route_track=(3141,hit))
 for rep in range(5):
  for budget in ([False,True] if rep%2==0 else [True,False]):
   k=make(); w=time.monotonic();tracking=dict(ctx)
   if budget:tracking['refinement_deadline']=w+.124
   result,info=k.plan(st,ref[:,:4],arm,f,d['plan_time'],tracking=tracking)
   end=time.monotonic()
   original=np.array(d['structured_valid'])[:18]
   reconstructed=np.array(info['structured_valid'])[:18]
   flag=None;v=None
   if result is not None:
    command=result[0][0].copy()
    command[:2]=base_command(command,k.limits)
    if cap is not None:command[0]=np.clip(command[0],-cap,cap)
    v=command[:2].tolist()
    try:
     checked=checked_first_step(k,st,command,strict,d['plan_time'],hit,forecast_timing={})
     flag='pass' if np.max(abs(checked[5:11]-st[5:11]))<=.03 else 'arm_lead'
    except ValueError as exc:flag=str(exc)
   elapsed=time.monotonic()-w
   out.append(dict(t=stamp(x),seq=seq,budget=budget,rep=rep,archived_structured=int(sum(original)),replay_structured=int(sum(reconstructed)),equal_structured=bool(np.array_equal(original,reconstructed)),equal_obstruction=bool(np.array_equal(info['base_obstruction_search']['valid'],d['base_obstruction_search']['valid'])),stored_elapsed=d['planning_elapsed_ms'],search_ms=round(1000*(end-w),3),capture_prefix_total_ms=round(1000*elapsed,3),prefix_check=flag,command=v,attempted=info['candidates'],reason=info.get('search_budget_stop'),nvalid=info['feasible']))
 print(seq,'done',flush=True)
(test/'budget_replay.json').write_text(json.dumps({'method':'Fresh kernels use exact capture state, map sequence, native geometry/phase and obstacles. The carried previous sequence and original PRNG state are unavailable; compare 18 deterministic structured candidates only. Local timings include planner and source-time first-step recheck only, not full ROS delivery or its asynchronous changes. Each configuration run five times alternating order.','rows':out},indent=2))
for t in sorted(set(x['t'] for x in out)):
 for b in [False,True]:
  v=[x for x in out if x['t']==t and x['budget']==b]
  print(t,b,'median search/prefix total',np.median([x['search_ms'] for x in v]),np.median([x['capture_prefix_total_ms'] for x in v]),[(x['reason'],x['prefix_check'],x['equal_structured'],x['nvalid']) for x in v])

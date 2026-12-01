"""Audit a corrected pass-tail nomination against an unchanged parallel pass. Check both on actual captured geometry; this is a single-step replay."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from inspect import getsource
from datetime import datetime
import time
from copy import copy
from dataclasses import replace
import numpy as np, sys, pickle, json, yaml,rosbag
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'outputs/realtime_detour_20261128'))
import replay_decisions as r
r.BAGS=root/'experiments/online_remani_validation/results/real_test_20261129-115953'
source=Path(sys.argv[1]) if len(sys.argv)>1 else root/'src/mm_remani/scripts/mppi/active_arm_mppi.py'
spec=spec_from_file_location('tail_impl',source);m=module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
src=getsource(r.collect);src=src.replace("if search and 'hit_xy' in search and 'valid' in search:","if payload.get('state')=='command_delivered' and payload.get('selection')=='detour_rejoin' and payload['pass_guidance']['stage']=='pass_tail':")
env=r.__dict__.copy();exec(src,env)
rows,skip=env['collect']();by_seq={}
for row in rows:by_seq.setdefault(row[3][0],[]).append(row)
cfg=yaml.safe_load((r.BAGS/'meta/vehicle-live-parameters.yaml').read_text());p=cfg['whole_body_mppi']
model=r.PiperArmModel.from_parameters(cfg['remani_planner_node'],root/'src/my_description/robot/mm.urdf',root/'src/mm_remani/config/mppi_shoulder_wrist_proxy.json');model.lower[5]=max(-.35,model.lower[5]);model.upper[5]=min(.35,model.upper[5])
k=m.WholeBodyMPPI(model,p['base_limits'],(model.lower,model.upper,p['arm_velocity'],p['arm_acceleration']),p['postures'],horizon=p['horizon'],step=1/p['rate_hz'],random_samples=0)
F=None;out=[]
for b in sorted(r.BAGS.glob('geometry_*.bag')):
 with rosbag.Bag(str(b)) as bag:
  for _,w,_ in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
   try:F=m.Snapshot.decode(np.frombuffer(w[1],'<f8',offset=12),F)
   except m.SnapshotCacheMiss:continue
   h=F.header;cell=h[11]
   for t,status,_,cap,_,msgs,phase,scale,last,limit in by_seq.get(int(h[2]),[]):
    state=cap[1];g=status['pass_guidance'];gear=g['gear'];tx=np.array(g['target']);n=r.NativeReferenceAdapter(k,k,continue_observed_detour=True)
    for msg in msgs:
     n.native.feed(msg,cap[2]);n.arm_pieces.extend((q.duration,np.asarray(q.data).reshape(8,8,order='F')[2:].copy()) for q in msg.trajectory)
    block=int(np.searchsorted([ts[-1] for ts in n.native.times],phase))
    if block>=len(n.native.refs):continue
    path=n.native.refs[block];ts=n.native.times[block];lo=max(0,np.searchsorted(ts,phase))
    if lo>=len(ts):continue
    near=lo+np.linalg.norm(path[lo:,:2]-state[:2],axis=1).argmin()
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1))];look=min(len(path)-1,arc.searchsorted(arc[near]+.45))
    axis=gear*np.array([np.cos(g['yaw']),np.sin(g['yaw'])]);normal=np.array([-axis[1],axis[0]]);outdir=normal*(1 if g['side']=='left' else -1)
    ahead=float((tx-state[:2])@axis);req=max(0.,(path[look,:2]-tx)@(-outdir))
    if ahead<=.05:continue
    body=k.spheres(state[None])[0];points=F.groups[F.track_ids.index(g['track_id'])][1].data
    gap=np.min((body[:,:2]-state[:2])@outdir-body[:,3])-np.max((points[:,:2]-state[:2])@outdir);reserve=(2*cell+h[25]+h[26]*h[16]+.5*h[27]*h[16]**2)
    poses=np.column_stack((np.linspace(state[:2],tx,1+int(np.ceil(ahead/cell))),np.full(1+int(np.ceil(ahead/cell)),state[2])))
    outer_gap=k.outward_map_clearance(poses[None],outdir[None],F)[0];fixed=model.fixed_spheres
    radius=np.max(np.linalg.norm(fixed[:,:2],axis=1)+fixed[:,3]);correction=min(req, max(0.,gap-reserve),.5*ahead,max(0.,radius-outer_gap))
    checks=[]
    if correction>1e-6:
     for target,parallel in ((tx,None),(tx-correction*outdir,tx)):
      rt=copy(k);rt.previous=None;rt._delivered_arc=None;rt.last_published_base=last
      guidance=dict(g,target=target.tolist(),remaining=float(np.linalg.norm(target-state[:2])))
      if parallel is not None:guidance['parallel_target']=parallel.tolist()
      sam=n._base_samples(phase,scale,state[2],block);_,_,end=n._base_reference(phase,scale,state[2]);arm=n._arm_samples(np.minimum(end,phase+scale*k.dt*np.arange(1,k.H+1)))
      ctx=dict(gear=gear,identity=(msgs[0].header.stamp.to_sec(),block),resume_distance=n.resume_distance,yaw_hold_speed=n.yaw_hold_speed,base_samples=sam,pass_guidance=guidance,base_speed_limit=limit)
      t0=time.perf_counter();ans,inf=rt.plan(state,sam[:,:4],arm,replace(F,hold_obstacle_endpoint_in_preview=True),cap[2],tracking=ctx);dt=time.perf_counter()-t0
      checks.append(dict(solve_ms=round(dt*1000,3),selection=inf.get('selection'),candidates=inf.get('candidates'),parallel_reused=(inf.get('pass_guidance') or {}).get('parallel_fallback',False),gap=inf.get('min_gap')))
    out.append(dict(t=r.clock(t),id=g['track_id'],before_after_checks=checks,source=g['target'],new=(tx-correction*outdir).tolist(),gap=gap,outer=outer_gap,reserve=reserve,req=req,native_look_distance_error=abs(min(arc[look]-arc[near],float((path[-1,:2]-state[:2])@axis))-ahead),correction=correction))
(Path(__file__).resolve().parent/'tail_replay.json').write_text(json.dumps(out,indent=2))
for ident in [5078,6466]:
 rr=[q for q in out if q['id']==ident];print(ident,len(rr),sum(q['correction']>.001 for q in rr),max(q['correction'] for q in rr),max(q['native_look_distance_error'] for q in rr))

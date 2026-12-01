"""Recompute the advisory for one closed-loop simulation using its captured snapshot and odometry."""
import argparse,json,math,sys,yaml,rosbag
from collections import defaultdict,Counter
from bisect import bisect_right
from pathlib import Path

import numpy as np

outdir=Path(__file__).resolve().parent
ws=outdir.parents[2]
sys.path.insert(0,str(ws/'src/mm_remani/scripts/mppi'))
sys.path.insert(0,str(ws/'outputs/realtime_detour_20261128'))
import replay_decisions as r
parser=argparse.ArgumentParser()
parser.add_argument('directory',type=Path)
parser.add_argument('--out',type=Path,default=outdir/'reversal_audit.json')
args=parser.parse_args()
p=args.directory
cfg=json.loads((p/'runtime_vehicle_params.json').read_text())
par=cfg['whole_body_mppi']
model=r.PiperArmModel.from_parameters(cfg['remani_planner_node'],ws/'src/my_description/robot/mm.urdf',
                                     ws/'src/mm_remani/config/mppi_shoulder_wrist_proxy.json')
advisor=r.WholeBodyMPPI(model,par['base_limits'],(model.lower,model.upper,par['arm_velocity'],par['arm_acceleration']),
                        par['postures'],horizon=par['horizon'],step=1/par['rate_hz'],random_samples=par['random_samples'])

events=[json.loads(l) for l in (p/'control_events.jsonl').open()]
statuses=[(r['ros_time'],r['data']) for r in events if r['kind']=='mppi_full']
progs=[(r['ros_time'],r['data']) for r in events if r['kind']=='controller_progress']
pt=[x[0] for x in progs];odom={};plans=defaultdict(list)
with rosbag.Bag(str(p/'planning.bag')) as b:
 for top,msg,rx in b.read_messages(['/sim/odom','/planning/trajectory']):
  if top=='/planning/trajectory':
   if msg.action==1:plans[msg.header.stamp.to_sec()].append((sum(float(x.duration) for x in msg.trajectory),msg.singul))
   continue
  pose=msg.pose.pose; v=msg.twist.twist;q=pose.orientation;yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
  odom[round(msg.header.stamp.to_sec(),6)]=[pose.position.x,pose.position.y,yaw,v.linear.x,v.angular.z]
times=np.array(list(odom));by=defaultdict(list);miss=0;close=[]
for t,s in statuses:
 d=s.get('candidate_diagnostics',{});cap=d.get('capture_inputs',{}) or {};h=cap.get('snapshot_header')
 if not h or s.get('reference_source')!='native_polynomial' or s.get('native_phase') is None:continue
 now=cap['checked_at'];stamp=round(cap['base_stamp'],6);odom_t=times[np.abs(stamp-times).argmin()];close.append(abs(odom_t-stamp))
 ip=bisect_right(pt,now)-1
 if ip<0 or progs[ip][1][0] not in plans:miss+=1;continue
 start=progs[ip][1][0];parts=plans[start];idx=min(len(parts)-1,np.searchsorted(np.cumsum([p[0] for p in parts]),s['native_phase']))
 by[int(h[2])].append((t,now,odom[odom_t],(start,idx),parts[idx][1],s.get('base_v'),abs(odom_t-stamp)))
prev=None;out=[];total=0;max_gap=0
with rosbag.Bag(str(p/'planning.bag')) as b:
 for top,msg,rx in b.read_messages(['/mppi/collision_snapshot'],raw=True):
  try:prev=r.Snapshot.decode(np.frombuffer(msg[1],'<f8',offset=12),prev)
  except r.SnapshotCacheMiss:prev=None;continue
  seq=int(prev.header[2])
  for t,now,z,identity,gear,cmd,nt in by.pop(seq,[]):
   flag=advisor.unconfirmed_approach(z,prev,now,dict(identity=identity,gear=gear));total+=1
   if flag:out.append((t,now,prev.header[3],z,cmd,nt))
profiles=Counter((s.get('base_obstruction_search') or {}).get('profile','other') for _,s in statuses
                 if s['state']=='command_delivered')
summary=dict(run=str(args.directory),status_messages=len(statuses),native_with_capture=len(close),
             missing_native_progress=miss,matched_captured_snapshots=total,
             missing_snapshot=sum(map(len,by.values())),maximum_feedback_stamp_error_s=max(close),
             recomputed_advisories=out,delivered_profiles=dict(profiles))
args.out.write_text(json.dumps(summary,indent=2)+'\n')
print(summary)

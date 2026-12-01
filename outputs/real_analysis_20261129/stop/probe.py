"""Read-only gate replay and pre-track lidar points for the two front encounters."""
from pathlib import Path
from dataclasses import replace
import datetime,json,sys,math,pickle
import numpy as np,rosbag,rospy,tf2_py,yaml
from scipy.spatial import cKDTree
ws=Path.cwd()
src=ws/'src/mm_remani/scripts'
sys.path[:0]=[str(src),str(src/'mppi')]
from active_arm_model import PiperArmModel
from active_arm_mppi import Snapshot,SnapshotCacheMiss,WholeBodyMPPI
from whole_body_mppi import checked_first_step
from velodyne_transformer import cloud_xyz,rigid_transform
out=ws/'outputs/real_analysis_20261129/stop'; folder=ws/'experiments/online_remani_validation/results/real_test_20261129-115953'
t0=datetime.datetime(2026,11,29,12,tzinfo=datetime.timezone(datetime.timedelta(hours=8))).timestamp()
D=pickle.load(open('/tmp/stop29.pkl','rb'))
stop=next(d for t,d in D['/mppi/status'] if 345.40<t<345.42)
ci=stop['candidate_diagnostics']['checked_inputs']; cap=stop['candidate_diagnostics']['capture_inputs']
p=yaml.safe_load((folder/'meta/vehicle-live-parameters.yaml').read_text());cfg=p['whole_body_mppi']
m=PiperArmModel.from_parameters(p['remani_planner_node'],ws/'src/my_description/robot/mm.urdf',ws/'src/mm_remani/config/mppi_shoulder_wrist_proxy.json')
m.lower[5],m.upper[5]=-.35,.35
k=WholeBodyMPPI(m,cfg['base_limits'],(m.lower,m.upper,cfg['arm_velocity'],cfg['arm_acceleration']),cfg['postures'],horizon=cfg['horizon'],step=1/cfg['rate_hz'],random_samples=cfg['random_samples'])
buf=tf2_py.BufferCore(rospy.Duration(1000))
for path in sorted(folder.glob('core_*.bag')):
 with rosbag.Bag(str(path)) as b:
  for top,msg,_ in b.read_messages(['/tf','/tf_static','/joint_states_single']):
   if top.endswith('states_single'):
    if abs(msg.header.stamp.to_sec()-ci['joint_stamp'])<1e-7:
     idx=[msg.name.index('joint%d'%i) for i in range(1,7)];qs=np.array(msg.position)[idx];qv=np.array(msg.velocity)[idx]
   else:
    for tr in msg.transforms:
     if top=='/tf_static':buf.set_transform_static(tr,'recording')
     elif (tr.header.frame_id,tr.child_frame_id) in [('camera_init','body'),('odom','base_link')]:buf.set_transform(tr,'recording')
odom=next(o for _,o in D['/odom'] if abs((o[5]+t0)-ci['base_stamp'])<1e-7)
state=np.r_[odom[:5],qs,qv]
scan={};prev=None; frames={}
for path in sorted(folder.glob('geometry_*.bag')):
 with rosbag.Bag(str(path)) as b:
  for a,e in ((251,262),(336,346)):
   if b.get_end_time()<t0+a or b.get_start_time()>t0+e:continue
   for topic,msg,_ in b.read_messages(['/velodyne_points','/mppi/collision_snapshot'],start_time=rospy.Time.from_sec(t0+a),end_time=rospy.Time.from_sec(t0+e)):
    if topic=='/velodyne_points':
     h=msg.header; t=h.stamp.to_sec()-t0
     r,xyz=rigid_transform(buf.lookup_transform_core('world','livox_frame',h.stamp)); pts=cloud_xyz(msg)@r.T+xyz
     if (251<t<262 or 336<t<346):frames[round(t,3)]=pts
    else:
     if msg.data[2]>5801:continue
     try: prev=Snapshot.decode(np.asarray(msg.data),prev)
     except SnapshotCacheMiss:continue
     if int(prev.header[2]) in (5799,5801):scan[int(prev.header[2])]=prev
pprint={}
for i in (5799,5801):
 sn=scan[i];now=(cap if i==5799 else ci)['checked_at']
 st=np.array(stop['candidate_diagnostics']['measured_state']) if i==5799 else state
 vv=k.lease_brake_states(st,np.zeros((1,8)),lease=.30)
 ss=np.repeat(vv[None],3,axis=0);ss[:,:,5:11]=st[5:11];ss[:,:,11:17]=0
 states=np.vstack([vv,ss.reshape(-1,17)]); times=now+np.tile(np.arange(len(vv))*k.collision_dt,4)
 body=k.spheres(states)
 entry={'state':st.tolist(),'snapshot':i,'capture_or_delivery':now-t0,'bounds':np.all((states[:,5:11]>=k.qmin)&(states[:,5:11]<=k.qmax)).item(),'configuration_min':float(k.model.configuration_gaps_batch(states[:,5:11]).min()),'lease_brake_s':round(times.max()-now,4)}
 # Moving-track branch of Snapshot.query, retaining the sphere and target identity.
 age=np.maximum(0.,times-sn.header[18])
 radii=body[:,:,3].copy()
 radii[:,:47]+=sn.header[11]
 entry['moving_track_minima']=[]
 for identity,(velocity,tree) in zip(sn.track_ids,sn.groups):
  assert np.any(velocity) and np.max(age)<=sn.header[16]
  moved=body[:,:,:3]-age[:,None,None]*velocity
  separation=tree.query(moved)[0]-radii
  envelope=sn.header[25]+sn.header[26]*age+.5*sn.header[27]*age**2
  gaps=separation-envelope[:,None]
  min_t,min_sphere=np.unravel_index(gaps.argmin(),gaps.shape)
  fixed_count=len(k.model.fixed_spheres)
  entry['moving_track_minima'].append({
   'tracker_id':int(identity),'velocity_m_s':velocity.tolist(),
   'fixed_base_min_m':float(gaps[:,:fixed_count].min()),'arm_min_m':float(gaps[:,fixed_count:].min()),
   'sphere_index':int(min_sphere),'fixed_sphere_count':fixed_count,
   'after_command_s':float(times[min_t]-now),'after_scan_s':float(age[min_t]),
   'uncertainty_m':float(envelope[min_t]),'physical_gap_at_predicted_location_m':float(separation[min_t,min_sphere])})
 hit=np.array(stop['candidate_diagnostics']['base_obstruction_search']['hit_xy'])
 entry['source_hit_to_swept_base_gap_m']=float((np.linalg.norm(body[:,:len(k.model.fixed_spheres),:2]-hit,axis=-1)-body[:,:len(k.model.fixed_spheres),3]-sn.header[11]).min())
 for name,test in [('full',sn),('static_map',replace(sn,groups=[],track_ids=())),('full_zero_velocity_uncertainty',replace(sn,header=sn.header.copy()))]:
  if name=='full_zero_velocity_uncertainty':test.header[26]=0.
  gap=test.query(body,times)[0]
  first=float(np.min(times[gap<0]-now)) if (gap<0).any() else None
  try:checked_first_step(k,st,np.zeros(8),test,now,base_hit=hit,forecast_timing={});accept=True
  except ValueError as ex:accept=str(ex)
  entry[name]={'min_gap_m':float(gap.min()),'first_negative_after_s':first,'checked_first_step':accept,'start_gap_m':float(gap[0])}
 pprint[i]=entry
(out/'brake_gate.json').write_text(json.dumps(pprint,indent=2)+'\n')
# Trace back from first measured track points, using connected torso-height components near last matched position.
# Keep each whole component, report ambiguous alternatives; never treat an edge pixel alone as a person.
traces={}
for ident,tm in ((5078,261.135),(6466,345.235)):
 first=next(v[2] for t,v in D['/dynamic_points'] if len(v[2]) and (v[2][:,7]==ident).any())
 last=np.median(first[(first[:,7]==ident)&(first[:,2]>=.5),:2],axis=0)
 rows=[]
 for t,pcloud in sorted([(u,p) for u,p in frames.items() if tm-7<u<=tm+.03],reverse=True):
  pts=pcloud[(pcloud[:,2]>.45)&(pcloud[:,2]<1.65)]
  near=pts[np.linalg.norm(pts[:,:2]-last,axis=1)<.63]
  if len(near)<6:break
  tree=cKDTree(near[:,:2]);neigh=tree.query_ball_point(near[:,:2],.13)
  unvisited=set(range(len(near))); comps=[]
  while unvisited:
   ids=[unvisited.pop()];idx=0
   while idx<len(ids):
    more=unvisited.intersection(neigh[ids[idx]]);unvisited-=more;ids.extend(more);idx+=1
   c=near[ids]
   if len(c)>=6 and np.ptp(c[:,2])>.30:
    median=np.median(c[:,:2],axis=0)
    if np.linalg.norm(median-last)<.28:comps.append((np.linalg.norm(median-last),c,median))
  if not comps:break
  dist,c,last=min(comps,key=lambda z:z[0]);rows.append({'scan_s':t,'n':len(c),'x':float(last[0]),'y':float(last[1]),'z_span':np.ptp(c[:,2]).item(),'xy_span':np.ptp(c[:,:2],axis=0).tolist(),'matched_components':len(comps),'center_step_m':float(dist)})
 traces[ident]=rows
(out/'visible_cluster.json').write_text(json.dumps(traces,indent=2)+'\n')
print('gate',pprint)
for id,rows in traces.items():print('track',id,'trace length',len(rows),'first',rows[-1] if rows else None,'latest',rows[0] if rows else None)

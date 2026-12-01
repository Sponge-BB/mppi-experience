"""Read-only scan, tracker, route and cell cross-check for the November 26 real trial."""
import json,re,struct,sys
from collections import Counter
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import rosbag, rospy, tf2_py
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2
from geometry_msgs.msg import TransformStamped
import io
DEST=Path(__file__).resolve().parent
TRIAL=DEST.parent.parent
WS=next(p for p in TRIAL.parents if (p/'devel/setup.bash').exists())
sys.path.insert(0,str(WS/'src/mm_remani/scripts/mppi'))
from native_reference import NativeReference
SAMPLES=['19:46:'+x for x in ['21.5','23.1','25.5','29.0','33.0','35.2','37.5','40.0','43.8','46.0','49.0']]+['19:47:'+x for x in ['32.0','35.3','37.0','39.5','42.0','45.0','47.0','48.7','49.3','50.3','54.0','58.0']]
def stamp(s):return datetime.strptime('2026-11-26T'+s,'%Y-%m-%dT%H:%M:%S.%f' if '.' in s else '%Y-%m-%dT%H:%M:%S').replace(tzinfo=timezone(timedelta(hours=8))).timestamp()
def wall(t):return datetime.fromtimestamp(t).strftime('%H:%M:%S.%f')[:-3]
def arr(raw):
 off=4
 for _ in range(struct.unpack_from('<I',raw)[0]):off+=12+struct.unpack_from('<I',raw,off)[0]
 return np.frombuffer(raw,dtype='<f8',count=struct.unpack_from('<I',raw,off+4)[0],offset=off+8)
def points(m):
 types={5:'<i4',6:'<u4',7:'<f4'}
 return np.frombuffer(m.data,dtype=dict(names=[f.name for f in m.fields],formats=[types[f.datatype] for f in m.fields],offsets=[f.offset for f in m.fields],itemsize=m.point_step))
def xyz(p):return np.column_stack([p[k] for k in 'xyz'])
def lookup(buf,frame,stamp):
 tr=buf.lookup_transform_core('world',frame,stamp).transform;q=tr.rotation;v=tr.translation
 return Rotation.from_quat([q.x,q.y,q.z,q.w]),np.array([v.x,v.y,v.z])
def ptn(v):return np.round(np.asarray(v,dtype=float),3).tolist()
def target(t):
 idx=np.argmin(np.abs(times-t))
 return idx if abs(t-times[idx])<.11 else None
def near(a,t):return min(a,key=lambda x:abs(x[0]-t))
def reason(msg,k):return re.search(r'\b'+k+r'=\[([^\]]+)\]',msg)
times=np.array([stamp(x) for x in SAMPLES]);buf=tf2_py.BufferCore(rospy.Duration(600));routes=[];r=NativeReference();present=None
traces=[];odom=[];events=[];health=[];obs_age=[];last_route=None
for f in sorted(TRIAL.glob('core*.bag')):
 with rosbag.Bag(str(f)) as b:
  for n,m,tm in b.read_messages(['/tf','/tf_static','/odom','/dynamic_points','/planning/trajectory','/rosout_agg','/dynamic_obstacle_tracker/perception_healthy','/dynamic_obstacle_tracker/input_age']):
   t=tm.to_sec()
   if n.startswith('/tf'):
    for tr in m.transforms:
     if n!='/tf_static' and (tr.header.frame_id,tr.child_frame_id) not in [('camera_init','body'),('odom','base_link')]:continue
     raw_transform=io.BytesIO();tr.serialize(raw_transform);stamped=TransformStamped().deserialize(raw_transform.getvalue())
     if n=='/tf_static':buf.set_transform_static(stamped,'bag')
     else:buf.set_transform(stamped,'bag')
   elif n=='/odom':odom.append((t,[m.pose.pose.position.x,m.pose.pose.position.y,m.twist.twist.linear.x]))
   elif n=='/rosout_agg':
    if m.name=='/remani_planner_node' and '[LiveCollisionStop]' in m.msg and 'hit_valid=1' in m.msg:
     s=m.msg;fusion=float(re.search(r'fusion_stamp=([\d.]+)',s)[1]);cell=np.fromstring(reason(s,'voxel_center')[1],sep=' ');events.append(dict(stamp=fusion,when=wall(t),cell=ptn(cell),sphere=int(re.search(r'base_sphere=(-?\d+)',s)[1]),map_spot=None,last_endpoints=[]))
   elif n=='/planning/trajectory':
    act=r.feed(m,t)
    if act in ('append','replace'):
     last_route=(r.start,np.vstack(r.refs)[:,:2]);routes.append((t,last_route,True))
    elif act=='cancel' and last_route:routes.append((t,last_route,False))
   elif n=='/dynamic_obstacle_tracker/perception_healthy':health.append((t,bool(m.data)))
   elif n=='/dynamic_obstacle_tracker/input_age':obs_age.append((t,m.data))
   else:
    a=points(m);groups={}
    for k in np.unique(a['track_id']):
     u=a[a['track_id']==k];groups[int(k)]=(xyz(u),np.array([u[l][0] for l in ('vx','vy','vz')]))
    traces.append((t,groups))
chosen=[{} for _ in SAMPLES];best={};field=None
for f in sorted(TRIAL.glob('geometry_*.bag')):
 with rosbag.Bag(str(f)) as b:
  for n,raw,tm in b.read_messages(['/mppi/collision_snapshot','/velodyne_points'],raw=True):
   if n=='/mppi/collision_snapshot':
    a=arr(raw[1]);h=a[:32]
    if h[4]!=1:continue
    generation=tuple(h[[5,6,7,8,9,10,11,14,17]])
    if h[20]==1:
     field=a[32+7*int(h[12]+h[13]):].reshape(h[5:8].astype(int));fieldkey=generation
    if field is None or generation!=fieldkey:continue
    t=h[3];idx=target(t)
    if idx is not None and abs(t-times[idx])<best.get((idx,'map'),9):
     best[idx,'map']=abs(t-times[idx]);chosen[idx]['map']=(h.copy(),field.copy())
    for e in events:
     if abs(t-e['stamp'])<.002 and e['map_spot'] is None:
      ij=np.floor((e['cell']-h[8:11])/h[11]).astype(int)
      if np.all(ij>=0) and np.all(ij<field.shape):e['map_spot']={'esdf':float(field[tuple(ij)]),'dynamic_points':int(h[13]),'h3':t}
   else:
    m=PointCloud2().deserialize(raw[1]);t=m.header.stamp.to_sec();idx=target(t)
    related=[e for e in events if -.001<=e['stamp']-t<=2.0]
    if idx is None and not related:continue
    try:lidar,origin=lookup(buf,m.header.frame_id,m.header.stamp);base_rot,base_pos=lookup(buf,'base_link',m.header.stamp)
    except tf2_py.TransformException:continue
    cloud=xyz(points(m));world=lidar.apply(cloud)+origin
    if idx is not None and abs(t-times[idx])<best.get((idx,'cloud'),9):
     chosen[idx]['cloud']=(t,world);best[idx,'cloud']=abs(t-times[idx])
    for e in related:
     mask=np.all(abs(world-e['cell'])<.025,axis=1)
     if np.any(mask):
      wb=world[mask];e['last_endpoints'].append({'stamp':t,'age_s':round(e['stamp']-t,4),'n':len(wb),'lidar_min':ptn(cloud[mask].min(axis=0)),'lidar_max':ptn(cloud[mask].max(axis=0)),'base':ptn(np.median(base_rot.inv().apply(wb-base_pos),axis=0))})
summary=[];windows=[]
for idx,t in enumerate(times):
 chosen_frame=chosen[idx];h,f=chosen_frame['map'];tc,world=chosen_frame['cloud'];dtime,groups=near(traces,t);od=near(odom,t)[1];rp=[x for x in routes if x[0]<=t][-1]
 xref,yref=(.39,.02) if t<stamp('19:47:00') else (.49,.07)
 ix=np.floor((np.array([xref-.22,yref-.18,.20])-h[8:11])/h[11]).astype(int)
 jx=np.ceil((np.array([xref+.22,yref+.18,1.45])-h[8:11])/h[11]).astype(int)
 ix=np.maximum(ix,0);jx=np.minimum(jx,f.shape)
 if (ix>=jx).any():raise RuntimeError('reference cylinder outside cache')
 zroi=f[tuple(slice(x,y) for x,y in zip(ix,jx))];rawroi=(np.abs(world[:,0]-xref)<.22)&(np.abs(world[:,1]-yref)<.18)&(world[:,2]>.20)&(world[:,2]<1.45)
 info={'requested':wall(t),'map':wall(h[3]),'scan':wall(tc),'live_reference':rp[2],'route_stamp':rp[1][0],'base':ptn(od),'snapshot_dynamic_points':int(h[13]),'old_stationary_region':{'xy_center':ptn([xref,yref]),'approx_occupied_cells_esdf_le_0':int((zroi<=0).sum()),'current_endpoints':int(rawroi.sum())},'tracks':[]}
 for ident,(u,vel) in groups.items():
  center=np.mean(u,axis=0);route=rp[1][1];rd=cKDTree(route)
  rdists=rd.query(u[:,:2],k=1)[0];cp=rd.query(center[:2],k=1)[0]
  ij=np.floor((u-h[8:11])/h[11]).astype(int);ij=np.unique(ij,axis=0);ij=ij[((ij>=0)&(ij<f.shape)).all(axis=1)]
  vals=f[tuple(ij.T)]
  info['tracks'].append({'id':ident,'n':len(u),'center':ptn(center),'velocity':ptn(vel),'bounds':[ptn(u.min(axis=0)),ptn(u.max(axis=0))],'horizontal_distance_center_to_base_m':round(np.linalg.norm(center[:2]-od[:2]),3),'horizontal_distance_center_to_route_m':round(cp,3),'horizontal_nearest_observed_surface_to_route_m':round(rdists.min(),3),'n_track_voxels':len(ij),'n_track_voxels_on_occupied_esdf':int((vals<=0).sum())})
 summary.append(info)
for tid,a,b in [(1199,'19:46:25','19:46:34'),(2384,'19:47:40','19:47:45')]:
 lo,hi=stamp(a),stamp(b);fr=[(t,g[tid]) for t,g in traces if lo<=t<hi and tid in g]
 centered=np.stack([np.mean(u[0],axis=0) for t,u in fr]);speed=[np.linalg.norm(u[1]) for t,u in fr]
 moves=[near(odom,t)[1][:2] for t,u in fr];dist=np.linalg.norm(centered[:,:2]-moves,axis=1);dt=[d for t,d in obs_age if lo<=t<hi];hcount=Counter(v for t,v in health if lo<=t<hi)
 windows.append(dict(interval=[a,b],id=tid,n_seen=len(fr),n_all=sum(lo<=t<hi for t,g in traces),zero_speed_frames=sum(s<1e-5 for s in speed),center_motion_range=[ptn(centered.min(axis=0)),ptn(centered.max(axis=0))],distance_base_to_cluster_center_range=ptn([dist.min(),dist.max()]),tracker_health_counts=dict(hcount),input_age_median_max_s=ptn([np.median(dt),max(dt)])))
out={'method':'ROS receipt time on this NUC in CST, except map and cloud samples independently nearest by sensor stamp. Tracked points from /dynamic_points in world; stationary cuboid counts outside timestamps only discriminate measured returns from existing zero distances. ESDF zero is a voxel-centre diagnostic, not unique object ownership. Route distances are 2D to 40-ms sampled actual /planning/trajectory centerline, including last available route if cancelled. Cluster centre is mean of observed surfaces, not geometric/person truth. Intervals identified from unlabelled bag.','windows':windows,'samples':summary,'low_voxel_stops':events}
(DEST/'perception_evidence.json').write_text(json.dumps(out,indent=2,default=lambda x:x.item())+'\n')

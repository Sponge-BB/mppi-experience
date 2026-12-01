from pathlib import Path
import json,datetime,collections
import rosbag, rospy, sys
from scipy.spatial.transform import Slerp,Rotation
import numpy as np
root=Path('/home/h/remani_ws/experiments/online_remani_validation/results/real_dynamic_20261124-101526')
def sec(t):return datetime.datetime.fromisoformat('2026-11-24T'+t+'+08:00').timestamp()
boot='--boot' in sys.argv
lo,hi=(sec('10:17:28'),sec('10:17:36')) if boot else (sec('10:17:35'),sec('10:20:30'))
thin=1 if boot else 5
def unpack(v):
 q=v.transform.rotation;p=v.transform.translation
 return [q.x,q.y,q.z,q.w],[p.x,p.y,p.z]
static={}; T=[]; xyz=[];quat=[]
for f in sorted(root.glob('core_*.bag')):
 with rosbag.Bag(str(f)) as b:
  for tp,m,bt in b.read_messages(topics=['/tf','/tf_static'],start_time=rospy.Time.from_sec(lo-61),end_time=rospy.Time.from_sec(hi+1)):
   for v in m.transforms:
    src=v.header.frame_id; child=v.child_frame_id
    if tp=='/tf_static':static[src,child]=unpack(v)
    elif (src,child)==('camera_init','body'):
     q,p=unpack(v); T.append(v.header.stamp.to_sec()); xyz.append(p);quat.append(q)
ts,idx=np.unique(T,return_index=True); qinterp=Slerp(ts,Rotation.from_quat(np.asarray(quat)[idx])); xyz=np.asarray(xyz)[idx]
rot_b_l,p_b_l=static['body','livox_frame'];rot_b_l=Rotation.from_quat(rot_b_l);p_b_l=np.array(p_b_l)
for k in [('world','map'),('map','camera_init')]:
 q,off=static[k];assert np.allclose(q,[0,0,0,1]) and np.allclose(off,[0,0,0]),(k,q,off)
freq=collections.Counter(); n=0
for f in sorted(root.glob('geometry_*.bag')):
 with rosbag.Bag(str(f)) as b:
  for tp,m,bt in b.read_messages(topics=['/velodyne_points'],start_time=rospy.Time.from_sec(lo),end_time=rospy.Time.from_sec(hi)):
   n+=1
   if n%thin:continue
   t=m.header.stamp.to_sec()
   ix=np.frombuffer(m.data,dtype=np.dtype({'names':['x','y','z'],'formats':['<f4']*3,'offsets':[0,4,8],'itemsize':m.point_step}));a=np.column_stack([ix[k] for k in ('x','y','z')]);a=a[np.isfinite(a).all(axis=1)];a=a[(np.linalg.norm(a,axis=1)<7.) & (np.linalg.norm(a,axis=1)>.30)]
   pos=np.array([np.interp(t,ts,xyz[:,j]) for j in range(3)]);rw=qinterp([t])[0];w=rw.apply(rot_b_l.apply(a)+p_b_l)+pos
   w=w[(w[:,2]>0.05)&(w[:,2]<2.)];ii=np.floor(w/.06).astype(int)
   assert np.abs(ii).max()<1023
   key=(ii[:,0]+1024)*2**22+(ii[:,1]+1024)*2**11+(ii[:,2]+1024)
   freq.update(np.unique(key).tolist())
kk=np.array([key for key,n in freq.items() if n>=3]);pts=(np.column_stack([kk//(2**22),kk//(2**11)%2048,kk%2048]).astype(float)-1024+.5)*.06
np.save('/tmp/remani_tracker_bootprior_1124.npy' if boot else '/tmp/remani_tracker_prior_1124.npy',pts.astype('<f4'))
(root/'predictor_validation'/('bootprior_background_recipe.json' if boot else 'preobserved_background_recipe.json')).write_text(json.dumps(dict(input='/velodyne_points transformed by recorded TF at scan stamps',window_local=[datetime.datetime.fromtimestamp(q).isoformat() for q in (lo,hi)], use_every_n_scans=thin,period_approx_s=.1*thin,selected=n//thin,voxel_m=.06,min_observations=3,point_count=len(pts),notes='Only an obstacle-tracker static reference built from scans ending before the trial; no future frames and no change to primary occupancy map. This is not a validated field deployment.'),indent=2)+'\n')
print('background',len(pts),n//thin)

"""Compare both sides with measured scan points, not obstacle prediction."""
from pathlib import Path
import json, pickle,sys
import numpy as np
from scipy.spatial import cKDTree
import rosbag,rospy,tf2_py,yaml
ws=Path.cwd();out=Path(__file__).resolve().parent
sys.path[:0]=[str(ws/'experiments/real_vehicle_analysis_20261125/outputs/p1_replay'),str(ws/'src/mm_remani/scripts'),str(ws/'src/mm_remani/scripts/mppi')]
import replay_filters as hist
import velodyne_transformer as filt
from active_arm_model import PiperArmModel
db=pickle.load(open('/tmp/side29.pkl','rb'))
p=ws/'experiments/online_remani_validation/results/real_test_20261129-115953'
model=PiperArmModel.from_parameters(yaml.safe_load((p/'meta/vehicle-live-parameters.yaml').read_text())['remani_planner_node'])
tree_tf,_,_=hist.load_feedback(sorted(p.glob('core_*.bag')))
o=np.array([v for _,v in db['/odom']]);g=db['/move_base_simple/goal']
times=np.array([q[0] for _,q in db['/dynamic_points']]);cls=[q[1] for _,q in db['/dynamic_points']]
items=[]
for f in sorted(p.glob('geometry*.bag')):
 with rosbag.Bag(str(f)) as b:
  for _,m,rx in b.read_messages(['/velodyne_points']):
   t=m.header.stamp.to_sec()
   goal=next((n for n in (2,4) if g[n-1][0]<=t<g[n][0]),0)
   if not goal:continue
   robot=o[np.argmin(abs(o[:,0]-t))]; x,y,yaw=robot[1:4]
   try: rot,org=filt.rigid_transform(tree_tf.lookup_transform_core('world',m.header.frame_id,m.header.stamp))
   except tf2_py.TransformException: continue
   raw=filt.cloud_xyz(m)@rot.T+org
   raw=raw[np.all(np.isfinite(raw),axis=1)&(raw[:,2]>=.08)&(raw[:,2]<=1.8)&(np.linalg.norm(raw[:,:2]-[x,y],axis=1)<2.8)]
   if len(raw)==0:continue
   stamp_idx=abs(times-t).argmin(); groups=cls[stamp_idx] if abs(times[stamp_idx]-t)<.055 else {}
   bodies=model._base_transform(model.fixed_spheres[None],[[x,y,yaw]])[0]
   c,s=np.cos(yaw),np.sin(yaw); flat=bodies[:,:2];rs=bodies[:,3]
   def closest(points):
    if not len(points):return None
    ds,ix=cKDTree(points[:,:3]).query(bodies[:,:3]);k=np.argmin(ds-rs)
    return [round(float(ds[k]-rs[k]),4)]+points[ix[k],:3].round(4).tolist()
   unassigned=np.ones(len(raw),dtype=bool)
   nearby={}
   for ident,a in groups.items():
    if not len(a):continue
    dd=cKDTree(a[:,:2]).query(raw[:,:2])[0];unassigned&=dd>.25
    local=(a[:,:2]-[x,y])@np.array([[c,-s],[s,c]])
    nearby[ident]=dict(mean=a.mean(axis=0).round(4).tolist(),median_xy=np.median(a[:,:2],axis=0).round(4).tolist(),min=a.min(axis=0)[:3].round(3).tolist(),max=a.max(axis=0)[:3].round(3).tolist(),gap=closest(a),local_center=local.mean(axis=0).round(4).tolist(),n=len(a))
   pts=raw[unassigned]; local=(pts[:,:2]-[x,y])@np.array([[c,-s],[s,c]]) if len(pts) else np.zeros((0,2))
   # Visible side flanks, excluding interior/fore-aft faces via azimuth.
   lf=(local[:,1]>.25)&(local[:,1]>0.55*abs(local[:,0]))
   rt=(local[:,1]<-.25)&(-local[:,1]>0.55*abs(local[:,0]))
   # Two spatial windows follow persistent returns at the outside of each turn.
   bounds = ((-1.05,-.72,-.86,-.40,.08,.65) if goal==2 else
             (1.30,1.50,-.43,-.25,.08,.50))
   lo=np.asarray(bounds[::2]); hi=np.asarray(bounds[1::2])
   patch=pts[np.all((pts>=lo)&(pts<=hi), axis=1)]
   items.append(dict(t=t,goal=goal,pose=robot[1:].round(5).tolist(),tracked=nearby,untracked=closest(pts),left=closest(pts[lf]),right=closest(pts[rt]),patch=closest(patch),patch_size=len(patch)))
pickle.dump(items,open('/tmp/side29_scan.pkl','wb'),4)
print('source_scan_rows',len(items))

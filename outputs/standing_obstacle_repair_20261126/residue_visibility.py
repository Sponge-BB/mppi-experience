"""Reconstruct the closed-loop simulator's visible MID360 returns from the saved plant/actor."""
from pathlib import Path
import csv,json,sys
import numpy as np
from scipy.spatial.transform import Rotation
import rosbag
from replay_stationary_margin import OUT,WS
sys.path.insert(0,str(WS/'src/mm_remani/scripts'))
from dynamic_rviz_scene import sensed_cloud
p=OUT/'release_center_1'
r=json.loads((p/'result.json').read_text()); offset=np.array(r['base_to_lidar_xyz_m']);bz=r['lidar_ground_z_m']-offset[2]
mount=Rotation.from_euler('xyz',r['base_to_lidar_rpy_deg'],degrees=True).as_dcm()
wall=np.array([(x,y,z) for x in np.arange(-4,4.001,.08) for y in (-3,3) for z in np.arange(.1,1.61,.12)]+[(x,y,z) for x in (-4,4) for y in np.arange(-3,3.001,.08) for z in np.arange(.1,1.61,.12)],dtype=np.float32)
od={}
with rosbag.Bag(str(p/'planning.bag')) as b:
 for _,m,t in b.read_messages(['/sim/odom']):
  q=m.pose.pose.orientation; v=m.pose.pose.position; od[round(m.header.stamp.to_sec(),3)]=np.array([v.x,v.y,Rotation.from_quat([q.x,q.y,q.z,q.w]).as_euler('xyz')[2]])
pose_times=np.array(list(od))
target=np.array([2.088,-1.482,1.149]); cells=np.array([[x,y,z] for x in [2.075,2.125] for y in [-1.525,-1.475] for z in [1.125,1.175]])
report=[];finger=set();exact=[0,0];min_sep=10
for j,row in enumerate(csv.DictReader((p/'sensor_visibility.csv').open())):
 t=float(row['t']);st=round(float(row['stamp_ros_s']),3)
 if t<7. or t>61:continue
 odt=pose_times[np.argmin(abs(pose_times-st))]; s=od[odt];R=Rotation.from_euler('z',s[2]).as_dcm();o=np.r_[s[:2],bz]+R@offset
 actor=dict(id=1,shape='aabb',center=[1.9532508541720235,min(0.,-1.75+.42*(t-7.6)),.78],size=[.38,.38,1.56]) if t>=7.6 else None
 cloud,vis=sensed_cloud(wall,actor,s,offset,bz,'mid360',mount)
 exact[0]+=vis['actor_visible_points']==int(row['actor_visible_points']);exact[1]+=1
 ray=cloud@mount.T@R.T; # Beam times out at production max range. Account for the mapper's ground filter.
 ray=ray[(ray[:,2]+o[2])>.15]
 end=o+ray
 ray=ray*np.minimum(1,4.5/np.maximum(np.linalg.norm(ray,axis=1),1e-9))[:,None]; hit=np.zeros(8,int); clear=hit.copy()
 for k,c in enumerate(cells):
  with np.errstate(divide='ignore',invalid='ignore'):
   lo=(c-.025-o)/ray;hi=(c+.025-o)/ray
  enter=np.min([lo,hi],axis=0).max(axis=1);leave=np.max([lo,hi],axis=0).min(axis=1)
  clear[k]=np.sum((leave>np.maximum(0.,enter))&(leave<1.-1e-6))
  hit[k]=np.sum(np.all(abs(end-c)<.025,axis=1))
 if t<12 or clear.any() or hit.any():
  report.append(dict(t=t,matching_actor_count=vis['actor_visible_points']==int(row['actor_visible_points']),hits=hit.tolist(),clear=clear.tolist()))
print('matching',exact,'first',[(q['t'],sum(q['hits']),sum(q['clear'])) for q in report if q['t']<8.7]); print('after 9',[(i,sum(q['clear'][i]>0 for q in report if q['t']>9)) for i in range(8)])
(OUT/'residue_visibility.json').write_text(json.dumps(dict(method='Reconstructed MID360 rays, native painted walls up to 1.54 m, original actor, original odometry nearest at each saved scan stamp, 4.5 m range; counts cross-checked against simulation visibility.',cells=cells.tolist(),actor_visibility_matches=exact,rows=report),indent=2)+'\n')

from pathlib import Path
from datetime import datetime
from collections import Counter
import math,json,struct,re,itertools
import numpy as np
import rospy,rosbag
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
out=Path(__file__).resolve().parent
bagdir=out.parents[1]
T=1795570598.634
stamp=rospy.Time.from_sec
def parse(blob):
 off=4
 for i in range(struct.unpack_from('<I',blob)[0]):off+=12+struct.unpack_from('<I',blob,off)[0]
 return np.frombuffer(blob,'<f8',count=struct.unpack_from('<I',blob,off+4)[0],offset=off+8)
def xyzbase(world,pose):
 x,y,a=pose; v=np.asarray(world)-[x,y,0];c,s=np.cos(a),np.sin(a)
 return np.stack([c*v[...,0]+s*v[...,1],-s*v[...,0]+c*v[...,1],v[...,2]],axis=-1)
def pose(msg):
 p,q=msg.pose.pose.position,msg.pose.pose.orientation
 return np.array([p.x,p.y,np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))])
with rosbag.Bag(str(bagdir/'core_2.bag')) as b:
 od=[(t.to_sec(),m.header.stamp.to_sec(),pose(m)) for _,m,t in b.read_messages(['/odom'],start_time=stamp(T-4),end_time=stamp(T+1))]
 logs=[(m.header.stamp.to_sec(),m.msg) for _,m,t in b.read_messages(['/rosout_agg'],start_time=stamp(T-4),end_time=stamp(T+1)) if m.name=='/remani_planner_node' and (('base_surface_gap=' in m.msg) or '[LiveCollisionStop]' in m.msg or 'Raised stopped-state' in m.msg)]
T=next(t for t,m in logs if 'base_surface_gap=0.001 m' in m)
odom=[x for x in od if x[0]<=T][-1]
print('hard stop',T,'actual from last odom',odom,'nearby',[(round(x[0]-T,3),round(x[1]-T,3),x[2][:2].tolist()) for x in od if abs(x[0]-T)<.15])
def query(h,dist,seeds,pose):
 c,s=np.cos(pose[2]),np.sin(pose[2])
 w=seeds[:,:3].copy()
 w[:,:2]=w[:,:2]@np.array([[c,s],[-s,c]])+pose[:2]
 coords=(w-h[8:11])/h[11]-.5
 vals=map_coordinates(dist,coords.T,order=1,prefilter=False,mode='nearest')
 gaps=vals-(seeds[:,3]-h[11])
 best=int(np.argmin(gaps));wp=w[best]
 cells=np.argwhere(dist<=1e-9)
 locs=h[8:11]+h[11]*(cells+.5)
 tree=cKDTree(locs); dd,i=tree.query(wp)
 ii=np.array(list(itertools.product(*[(v,v+1) for v in np.floor(coords[best]).astype(int)])))
 corners=h[8:11]+h[11]*(ii+.5)
 corners_d,corners_i=tree.query(corners)
 candidates=np.unique(corners_i)
 return dict(base_pose_world=pose.tolist(),min_gap_m=gaps[best],sphere=best,sphere_world=wp.tolist(),sphere_base=seeds[best,:3].tolist(),sphere_radius_m=seeds[best,3]-h[11],nearest_zero_voxel_world=locs[i].tolist(),nearest_zero_voxel_base=xyzbase(locs[i],pose).tolist(),corner_nearest_zero_voxels_world=locs[candidates].tolist(),corner_source_matches_field=bool(np.allclose(corners_d,dist[tuple(ii.T)],atol=1e-8)),cells_8=dist[tuple(ii.T)].tolist())
fields=[];dist=None
with rosbag.Bag(str(bagdir/'geometry_2.bag')) as b:
 for _,raw,t in b.read_messages(['/mppi/collision_snapshot'],raw=True,start_time=stamp(T-4),end_time=stamp(T+1.2)):
  a=parse(raw[1]);h=a[:32];nb=int(h[12]);nd=int(h[13]);prefix=32+7*(nb+nd)
  if h[20]:dist=a[prefix:].reshape(tuple(h[5:8].astype(int)))
  if dist is None or abs(h[3]-T)>.60:continue
  if fields and fields[-1]['esdf_seq']==h[29]:continue
  seeds=a[32:32+7*nb].reshape(-1,7);seeds=seeds[seeds[:,6]==0]
  rr=query(h,dist,seeds,odom[2]);rr.update(field_frame=h[2],esdf_seq=h[29],fusion_stamp=h[3],cache_acquire=h[17],record_received=t.to_sec())
  fields.append(rr)
  print(round(h[3]-T,4),round(t.to_sec()-T,4),h[29],round(rr['min_gap_m'],5),rr['sphere'],np.round(rr['nearest_zero_voxel_world'],3),np.round(rr['nearest_zero_voxel_base'],3),rr['corner_nearest_zero_voxels_world'])
(out/'footprint_distance.json').write_text(json.dumps(dict(ros_stop_time=T,odom_receipt=odom[0],odom_source=odom[1],read_scope='World registered map; yaw-only planning model. Compare reconstructed measured base spheres with adjacent ESDF generations using the last bag-received odometry before the hard-stop log source timestamp.',fields=fields,source_events=logs),indent=2)+'\n')

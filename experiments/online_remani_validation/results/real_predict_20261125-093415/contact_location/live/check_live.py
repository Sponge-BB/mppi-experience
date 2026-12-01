"""Compare current measured endpoints and distance-map cells with the reconstructed historical stop cell."""
from pathlib import Path
from collections import defaultdict
import json,struct
from datetime import datetime
import numpy as np
import rosbag,rospy,tf2_py
from tf.transformations import quaternion_matrix
from geometry_msgs.msg import TransformStamped
from io import BytesIO
from scipy.ndimage import map_coordinates
here=Path(__file__).resolve().parent
file=next(here.glob('[0-9]*.bag'))
world=np.array([-.475,-1.475,.175])
other=np.array([-.425,-1.425,.175])
targets=[world,other]
buffer=tf2_py.BufferCore(rospy.Duration(60))
def rigid(t):
 v=t.transform.translation;q=t.transform.rotation
 return quaternion_matrix([q.x,q.y,q.z,q.w])[:3,:3],np.array([v.x,v.y,v.z])
def points(m):
 if not hasattr(m,'fields'):return np.asarray([(v.x,v.y,v.z) for v in m.points],dtype=float).reshape(-1,3)
 offsets={f.name:f.offset for f in m.fields};endian='>' if m.is_bigendian else '<'
 dt=np.dtype({'names':['x','y','z'],'formats':[endian+'f4']*3,'offsets':[offsets[k] for k in 'xyz'],'itemsize':m.point_step})
 a=np.ndarray((m.height,m.width),dt,buffer=m.data,strides=(m.row_step,m.point_step));return np.stack([a[k].reshape(-1) for k in 'xyz'],axis=1)
def wire(blob):
 off=4
 for i in range(struct.unpack_from('<I',blob)[0]):off+=12+struct.unpack_from('<I',blob,off)[0]
 return np.frombuffer(blob,'<f8',count=struct.unpack_from('<I',blob,off+4)[0],offset=off+8)
def iso(t):return datetime.fromtimestamp(t).astimezone().isoformat(timespec='milliseconds')
rows=defaultdict(list);skipped=defaultdict(int);fields=[];previous=None
with rosbag.Bag(str(file)) as b:
 bounds=[iso(b.get_start_time()),iso(b.get_end_time())]
 for topic,m,t in b.read_messages(['/tf','/tf_static']):
  for tr in m.transforms:
   data=BytesIO();tr.serialize(data);typed=TransformStamped().deserialize(data.getvalue())
   (buffer.set_transform_static if topic=='/tf_static' else buffer.set_transform)(typed,'recorded')
 for topic,m,t in b.read_messages(['/cloud_registered','/livox/lidar','/livox/lidar_no_ground','/velodyne_points','/velodyne_points_mapping']):
  try:r,p=rigid(buffer.lookup_transform_core('world',m.header.frame_id,m.header.stamp))
  except tf2_py.TransformException:skipped[topic]+=1;continue
  w=points(m)@r.T+p;w=w[np.isfinite(w).all(1)]
  record={'t':m.header.stamp.to_sec(),'n':len(w)}
  for i,anchor in enumerate(targets):
   cells=((w>=anchor-.025)&(w<anchor+.025)).all(1)
   dist=np.linalg.norm(w-anchor,axis=1);j=int(dist.argmin()) if len(dist) else None
   record[str(i)]=[int(cells.sum()),int((dist<=.10).sum()),float(dist[j]) if j is not None else None,w[j].tolist() if j is not None else None]
  rows[topic].append(record)
 for _,m,t in b.read_messages(['/mppi/collision_snapshot'],raw=True):
  a=wire(m[1]);h=a[:32];offset=32+7*int(h[12]+h[13])
  if not h[4] or not h[20] or previous==h[29]:continue
  at=rospy.Time.from_sec(h[3])
  try:r,p=rigid(buffer.lookup_transform_core('world','base_link',at))
  except tf2_py.TransformException:continue
  grid=a[offset:].reshape(h[5:8].astype(int));cells=[tuple(np.floor((target-h[8:11])/h[11]).astype(int)) for target in targets]
  seeds=a[32:32+7*int(h[12])].reshape(-1,7);seeds=seeds[seeds[:,6]==0]; xy=seeds[:,:3].copy();xy[:,:2]=xy[:,:2]@r[:2,:2].T+p[:2]
  radius=seeds[:,3]-h[11]
  vals=map_coordinates(grid,((xy-h[8:11])/h[11]-.5).T,order=1,prefilter=False,mode='nearest')
  nearest_occupied=(h[8:11]+(np.argwhere(grid<1e-8)+.5)*h[11])
  fields.append(dict(time=iso(h[3]),seq=int(h[29]),values=[float(grid[c]) for c in cells],base_pose_xyz=p.tolist(),nearest_zero_to_historical_cell_m=float(np.linalg.norm(nearest_occupied-world,axis=1).min()) if len(nearest_occupied) else None,minimum_base_surface_gap_m=float((vals-radius).min())))
  previous=h[29]
summary={}
for topic,data in rows.items():
 summary[topic]={'frames':len(data),'no_exact_tf':skipped[topic]}
 for i,k in enumerate(('final_hard_stop','preceding_stop')):
  vals=[e[str(i)] for e in data];n=[v for v in vals if v[2] is not None];near=min(n,key=lambda v:v[2]) if n else None
  summary[topic][k]=dict(frames_with_hits=sum(v[0]>0 for v in vals),total_cell_hits=sum(v[0] for v in vals),frames_within_10cm=sum(v[1]>0 for v in vals),nearest_observed_distance_m=near[2] if near else None,nearest_observed_xyz=near[3] if near else None)
cellvals=np.array([f['values'] for f in fields]); gaps=[v['minimum_base_surface_gap_m'] for v in fields]
report=dict(capture=bounds,grid_cell_centers_world=[t.tolist() for t in targets],world_cells_are_half_open_5cm=True,topic_results=summary,full_unique_esdf_count=len(fields),occupied_frame_counts=(cellvals<1e-8).sum(axis=0).tolist() if len(cellvals) else [],live_physical_base_gap_range_m=[min(gaps),max(gaps)] if gaps else [],fields=fields)
(here/'live_evidence.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
print(bounds,[(k,v['frames'],v['final_hard_stop']) for k,v in summary.items()]);print('ESDF',len(fields),report['occupied_frame_counts'],report['live_physical_base_gap_range_m'])

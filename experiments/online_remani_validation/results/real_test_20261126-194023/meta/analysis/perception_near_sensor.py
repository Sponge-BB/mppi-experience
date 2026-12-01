"""Check whether the terminal low return recurs in sensor coordinates at distant vehicle poses."""
import json,struct
from pathlib import Path
import numpy as np
import rosbag
from sensor_msgs.msg import PointCloud2
from livox_ros_driver2.msg import CustomMsg
OUT=Path(__file__).resolve().parent
TRIAL=OUT.parent.parent
ref=np.array([-.37,-.59])
poses=[]
for p in sorted(TRIAL.glob('core*.bag')):
 with rosbag.Bag(str(p)) as b:
  for _,m,t in b.read_messages(['/odom']):
   poses.append([m.header.stamp.to_sec(),m.pose.pose.position.x,m.pose.pose.position.y])
poses=np.array(poses)
def xyzpc2(a):
 o={f.name:f.offset for f in a.fields};return np.ndarray((a.width,3),'<f4',buffer=a.data,offset=o['x'],strides=(a.point_step,4))
def livox(raw):
 # Header, uint64 timebase, uint32 point_num, uint8 lidar_id, uint8[3]rsvd, uint32 array count.
 seq,secs,ns,n=struct.unpack_from('<IIII',raw);j=16+n
 tm,count=struct.unpack_from('<QI',raw,j);num,=struct.unpack_from('<I',raw,j+16)
 assert count==num and len(raw)==j+20+num*19
 xyz=np.ndarray((num,3),'<f4',buffer=raw,offset=j+24,strides=(19,4))
 return secs+ns/1e9,raw[16:16+n].decode(),xyz
rows={}
for p in sorted(TRIAL.glob('geometry*.bag')):
 with rosbag.Bag(str(p)) as b:
  for n,raw,_ in b.read_messages(['/livox/lidar','/velodyne_points'],raw=True):
   if n=='/livox/lidar':
    t,fr,xyz=livox(raw[1])
   else:
    m=PointCloud2().deserialize(raw[1]);xyz=xyzpc2(m);t=m.header.stamp.to_sec();fr=m.header.frame_id
   if not poses[0,0]<=t<=poses[-1,0]:continue
   xy=np.array([np.interp(t,poses[:,0],poses[:,i]) for i in [1,2]])
   # Bounding range of the last-frame endpoints measured across all eight hard stops 19:48:41 onward.
   take=np.all((xyz>=[.035,-.115,.045])&(xyz<=[.100,-.035,.095]),axis=1);pts=xyz[take]
   rows.setdefault(n,[]).append(dict(t=t,frame=fr,xy=xy.tolist(),away=float(np.linalg.norm(xy-ref)),points=len(pts)))
res={}
for n,group in rows.items():
 r={}
 for name,sel in [('all',group),('away_over_1m',[t for t in group if t['away']>1]),('near_within20cm',[t for t in group if t['away']<.2])]:
  counts=np.array([t['points'] for t in sel]);active=[t['xy'] for t in sel if t['points']]
  r[name]=dict(frames=len(sel),with_echo=int((counts>0).sum()),number_points=int(counts.sum()),world_base_xy_minmax_when_present=[np.round(np.min(active,axis=0),3).tolist(),np.round(np.max(active,axis=0),3).tolist()] if active else [],peak=int(counts.max()) if len(counts) else 0)
 r['frames']=sorted(set(q['frame'] for q in group));res[n]=r
(OUT/'perception_near_sensor.json').write_text(json.dumps(dict(results=res,region_livox_m=[[.035,-.115,.045],[.1,-.035,.095]],method='Same small rectangular search region in respective sensor-frame streams. No point correspondence or deskew assumption between raw and FAST-LIO. Vehicle moved metre-scale across run. Recurrence alone does not prove a particular physical reflector.'),indent=2)+'\n')

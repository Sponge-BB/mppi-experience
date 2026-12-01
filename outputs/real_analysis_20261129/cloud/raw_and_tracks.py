"""Extract geometrically near front-side optical returns and recorded dynamic measurements."""
from pathlib import Path
import struct,json,csv,datetime,os
import numpy as np,rosbag
out=Path(__file__).resolve().parent; d=Path('experiments/online_remani_validation/results/real_test_20261129-115953')
dt=np.dtype([('offset','<u4'),('x','<f4'),('y','<f4'),('z','<f4'),('reflectivity','u1'),('tag','u1'),('line','u1')])
raw=[];band=[]; dyn=[]; rawframes=[]; dframes=[]
for p in sorted(d.glob('geometry_*.bag')):
 with rosbag.Bag(str(p)) as bag:
  for _,msg,t in bag.read_messages(['/livox/lidar'],raw=True):
   data=msg[1];_,sec,nsec,n=struct.unpack_from('<IIII',data);off=16+n
   timebase,count=struct.unpack_from('<QI',data,off);a=np.frombuffer(data,dt,offset=off+20);assert len(a)==count
   q=np.stack([a['x'],a['y'],a['z']],axis=-1);r2=np.einsum('ij,ij->i',q,q);finite=(r2>.07**2)&(r2<.4**2)
   stamp=sec+nsec/1e9
   # Keep raw detail only for the front and direct rear-upper bracket area above the sensor.
   keep=finite&(q[:,2]>-.035)&((q[:,0]>0) | ((q[:,0]>=-.16)&(q[:,0]<0)&(abs(q[:,1])<.09)&(q[:,2]>.045)))
   # The complete optical packet remains in the bag; choose up to 10 near-front points per scan for examples.
   front=finite&(q[:,2]>-.035)&(q[:,0]>0)
   ids=np.flatnonzero(front&(r2<=.2**2)); ids=ids[np.argsort(r2[ids])[:10]]
   if len(ids):
    raw.append(np.c_[np.full(len(ids),stamp),q[ids],a['offset'][ids],a['reflectivity'][ids],a['tag'][ids],a['line'][ids]])
   mask=(q[:,0]>=-.13)&(q[:,0]<=-.05)&(abs(q[:,1])<=.055)&(q[:,2]>=.055)&(q[:,2]<=.13)
   rawframes.append([stamp,int(len(a)),int(keep.sum()),int(front.sum()),int(mask.sum()),int((front&(r2<=.15**2)).sum()),int((front&(r2<=.2**2)).sum())])
for p in sorted(d.glob('core_*.bag')):
 with rosbag.Bag(str(p)) as bag:
  for _,msg,t in bag.read_messages(['/dynamic_points']):
   if not msg.width:continue
   arr=np.ndarray((msg.width,8),dtype='<f4',buffer=msg.data,strides=(msg.point_step,4));stamp=msg.header.stamp.to_sec()
   dframes.append((stamp, msg.width))
   near=(abs(arr[:,0]-1.075)<=.50)&(abs(arr[:,1]+.225)<=.50)&(arr[:,2]<1.0)
   if near.any():
    ids=np.ndarray((msg.width,),dtype="<u4",buffer=msg.data,offset=28,strides=(msg.point_step,))
    dyn.append(np.c_[np.full(int(near.sum()),stamp),arr[near,:7],ids[near]])
np.savez_compressed(out/'raw_track_evidence.npz',optical=np.concatenate(raw) if raw else np.empty((0,8)),frames=np.asarray(rawframes),dynamic=np.concatenate(dyn) if dyn else np.empty((0,9)),dynamic_frames=np.asarray(dframes))
print('raw scans',len(rawframes),'front samples',sum(map(len,raw)), 'nonempty tracks',len(dframes),'local dynamic',sum(map(len,dyn)))

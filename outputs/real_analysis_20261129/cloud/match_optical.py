"""Match a filtered hit with a raw point in the same sweep, including its Livox quality byte."""
import collections,csv,struct
from pathlib import Path
import rospy,rosbag,numpy as np
out=Path(__file__).resolve().parent
root=Path('experiments/online_remani_validation/results/real_test_20261129-115953')
hits=collections.defaultdict(list)
for row in csv.DictReader((out/'hit_endpoints.csv').open()):
 if row['topic']=='/velodyne_points':hits[float(row['source_time'])].append(row)
timestamps=np.asarray(sorted(hits))
raw_dtype=np.dtype([('offset','<u4'),('x','<f4'),('y','<f4'),('z','<f4'),('reflectivity','u1'),('tag','u1'),('line','u1')])
# Collect the exact point time/reflectivity preserved in velodyne_points.
feat={}
for file in sorted(root.glob('geometry_*.bag')):
 with rosbag.Bag(str(file)) as bag:
  for _,m,_ in bag.read_messages(['/velodyne_points'],start_time=rospy.Time.from_sec(timestamps[0]-.4),end_time=rospy.Time.from_sec(timestamps[-1]+1)):
   stamp=m.header.stamp.to_nsec()/1e9
   if stamp not in hits:continue
   cols=[(f.name,f.offset) for f in m.fields]
   if not feat:print('columns',cols,flush=True)
   arr={f.name:np.ndarray(shape=(m.width,),buffer=m.data,dtype='<f4',offset=f.offset,strides=(m.point_step,)) for f in m.fields}
   q=np.column_stack([arr[v] for v in 'xyz'])
   for row in hits[stamp]:
    target=[float(row['lidar_'+k]) for k in 'xyz'];index=np.flatnonzero((q==target).all(axis=1));assert len(index)==1
    # PCL points that went through the ground or self filter can lack curvature (per-point time).
    feat[(stamp,*target)]={k:float(arr[k][index[0]]) for k in ('intensity','curvature') if k in arr}
results=[];far=collections.Counter();close=collections.Counter()
for file in sorted(root.glob('geometry_*.bag')):
 with rosbag.Bag(str(file)) as bag:
  for _,wire,_ in bag.read_messages(['/livox/lidar'],raw=True,start_time=rospy.Time.from_sec(timestamps[0]-.4),end_time=rospy.Time.from_sec(timestamps[-1]+1)):
   data=wire[1]; _,sec,nsec,n=struct.unpack_from('<IIII',data);off=16+n
   timebase,count=struct.unpack_from('<QI',data,off);a=np.frombuffer(data,raw_dtype,offset=off+20);assert len(a)==count
   start=sec+nsec/1e9;end=start+a['offset'].max()/1e9
   near_idx=int(abs(timestamps-end).argmin()); stamp=timestamps[near_idx]
   q=np.column_stack([a[name] for name in 'xyz']);r2=(q*q).sum(axis=1);ff=(r2>=.2**2)&(r2<=7**2);nn=(r2>=.07**2)&(r2<.2**2)&(q[:,0]>0)&(q[:,2]>-.035)
   for counter,mask in [(far,ff),(close,nn)]:
    tags,cnt=np.unique(a['tag'][mask],return_counts=True);counter.update(dict(zip(tags.tolist(),cnt.tolist())))
   # FAST-LIO scan stamp is the end of this packet.
   if abs(end-stamp)>.004:continue
   for row in hits[stamp]:
    target=np.asarray([float(row['lidar_'+k]) for k in 'xyz']); features=feat[(stamp,*target)]
    dist=np.linalg.norm(q-target,axis=1)
    considered=np.argsort(dist)[:2]; i,j=considered
    ts_match=None
    if 'curvature' in features:
     ts_match=int(np.abs(a['offset'].astype(float)-features['curvature']*1e6).argmin())
    results.append([stamp,row['cell'],start,end-stamp,*target,*q[i],dist[i],dist[j],int(a['tag'][i]),int(a['reflectivity'][i]),int(a['line'][i]),int(a['offset'][i]),features.get('intensity'),features.get('curvature'),int(i),ts_match])
print('found',len(results),'feat',len(feat),'far quality',far,'nearall quality',close)
with (out/'device_hit_matches.csv').open('w') as fp:
 w=csv.writer(fp);w.writerow('scan_end cell raw_packet_start raw_end_minus_scan_end lidar_x lidar_y lidar_z raw_x raw_y raw_z distance next_candidate_distance tag reflectivity line raw_offset_ns filtered_intensity filtered_curvature raw_index time_matched_index'.split());w.writerows(results)

"""Read-only 2-Hz visual evidence from the already-published sparse planning scan."""
import collections,json,math,os,signal,struct,time,threading
from pathlib import Path
import rospy
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import Odometry
from tf2_msgs.msg import TFMessage
D=Path(__file__).resolve().parent
stop=threading.Event(); lock=threading.RLock(); counts=collections.Counter(); poses=collections.deque(maxlen=12);static={}
tn='/velodyne_points_mapping'; last_sample=-1e9; total=0; max_ms=0.;latest=None; reason=''; start=time.monotonic()
def put(name,row):
 p=D/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(row,indent=2)+'\n');t.replace(p)
def tf(msg):
 with lock:
  for t in msg.transforms:
   a=t.transform
   static[t.header.frame_id+' -> '+t.child_frame_id]=[t.header.stamp.to_nsec(),a.translation.x,a.translation.y,a.translation.z,a.rotation.x,a.rotation.y,a.rotation.z,a.rotation.w]
  put('front_tf_static.json',static)
def odom(msg):
 p=msg.pose.pose
 with lock:poses.append([msg.header.stamp.to_nsec(),msg.header.frame_id,msg.child_frame_id,p.position.x,p.position.y,p.position.z,p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w])
def cb(anymsg):
 global last_sample,total,max_ms,latest,reason
 with lock:
  counts['wire_received']+=1
  mono=time.monotonic()
  if mono-last_sample<.5 or stop.is_set():return
  last_sample=mono
  if len(anymsg._buff)>1024**2:counts['skipped_over_1MiB']+=1;return
  try:
   m=PointCloud2().deserialize(anymsg._buff)
   # The particular /velodyne_points_mapping writer emits packed little-endian xyz in livox_frame.
   if (m.header.frame_id.lstrip('/')!='livox_frame' or m.height!=1 or m.point_step!=12 or m.is_bigendian or len(m.data)!=m.width*12 or
       [(f.name,f.offset,f.datatype,f.count) for f in m.fields]!=[('x',0,7,1),('y',4,7,1),('z',8,7,1)]):
    counts['skipped_unknown_geometry']+=1;return
   xyz=struct.Struct('<fff').unpack_from; stride=max(1,(m.width+4095)//4096); cells={};roi=0
   for i in range(0,m.width,stride):
    x,y,z=xyz(m.data,i*12)
    if not (0<x<=3 and x*x+y*y+z*z<=9 and math.isfinite(z)):continue
    roi+=1
    key=(int(x/.12),math.floor(y/.12),math.floor(z/.12))
    if key not in cells:cells[key]=(x,y,z)
   step=max(1,len(cells)/192); reps=list(cells.values()); pts=[[round(1000*a) for a in reps[min(int(i*step),len(reps)-1)]] for i in range(min(len(reps),192))]
   stamp=m.header.stamp.to_nsec(); pose=min(poses,key=lambda p:abs(p[0]-stamp)) if poses else None
   row=dict(seq=m.header.seq,stamp_ns=stamp,frame=m.header.frame_id,reception_ns=time.time_ns(),scan_n=m.width,examined_stride=stride,roi_sampled_hits=roi,voxel_n=len(cells),xyz_mm=pts,nearest_fastlio=pose)
   encoded=json.dumps(row,separators=(',',':'),allow_nan=False)+'\n'
   if total+len(encoded)>32*1024**2:reason='preview_32MiB_limit';stop.set();return
   stream.write(encoded);total+=len(encoded);counts['stored_frames']+=1
   if pts:counts['frames_with_front_points']+=1
   latest={'stamp_ns':stamp,'kept':len(pts),'seq':m.header.seq,'frame':m.header.frame_id};max_ms=max(max_ms,1000*(time.monotonic()-mono))
  except (ValueError,AttributeError,struct.error,OverflowError) as e:counts['parse_error']+=1
def status():
 with lock:put('front_preview_status.json',dict(wall=time.time(),pid=os.getpid(),topic=tn,counts=dict(counts),latest=latest,bytes_on_disk=total,maximum_sample_ms=round(max_ms,2),closed=stop.is_set(),reason=reason,connections=cloud_sub.get_num_connections(),node=rospy.get_name()))
for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:stop.set())
rospy.init_node('readonly_front_evidence_20261119',disable_signals=True,disable_rosout=True)
with (D/'front_preview.jsonl').open('a',buffering=1) as stream:
 total=stream.tell()
 cloud_sub=rospy.Subscriber(tn,rospy.AnyMsg,cb,queue_size=1,buff_size=1024**2)
 ss=rospy.Subscriber('/tf_static',TFMessage,tf,queue_size=6)
 osub=rospy.Subscriber('/Odometry',Odometry,odom,queue_size=2)
 try:
  while not stop.is_set() and not rospy.is_shutdown():
   if (D/'closed.json').exists() or (D/'STOP').exists() or time.monotonic()-start>7200:reason='primary_recorder_closed_or_limit';break
   if time.time()-(D/'status.json').stat().st_mtime>120:reason='primary_heartbeat_missing';break
   status();stop.wait(3)
 finally:
  stop.set();cloud_sub.unregister();ss.unregister();osub.unregister();status()
  rospy.signal_shutdown('preview complete')

import os,sys,socket,time,json,subprocess,signal,xmlrpc.client,threading,collections,datetime as dt,struct
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
root=Path('/home/h/remani_ws')
run=root/'experiments/online_remani_validation/results/real_dynamic_20261124-101526'
out=run/'predictor_validation';out.mkdir(exist_ok=True)
mode=sys.argv[1] if len(sys.argv)>1 else 'default'
port={'default':17643,'range3':17644,'preobserved':17645,'r3c22':17646,'r3c24':17647,'r35v12c24':17648,'bootprior':17649}[mode]
os.environ.update(ROS_MASTER_URI='http://127.0.0.1:'+str(port),ROS_IP='127.0.0.1',ROS_HOSTNAME='127.0.0.1',ROS_LOG_DIR='/tmp/remani_predictor_1124_logs_'+mode,ROS_HOME='/tmp/remani_predictor_1124_home_'+mode)
import rosbag,rospy,roslaunch
from rosgraph_msgs.msg import Clock,Log
from std_msgs.msg import Int32,Float64,Bool,Header
from tf2_msgs.msg import TFMessage
from sensor_msgs.msg import PointCloud2
from sensor_msgs import point_cloud2
day='2026-11-24T'
def sec(ss):return dt.datetime.fromisoformat(day+ss+'+08:00').timestamp()
beg,end=sec('10:20:34'),sec('10:21:11')
def fmt(z):return dt.datetime.fromtimestamp(z).strftime('%H:%M:%S.%f')[:-3]
master=xmlrpc.client.ServerProxy(os.environ['ROS_MASTER_URI'])
procs=[];handles=[]; statics={}; dyn=[]; frames=[]; rawstats={}; points=[];logs=[]; keydata={}
for f in sorted(run.glob('core_*.bag')):
 with rosbag.Bag(str(f)) as b:
  for t,m,bt in b.read_messages(topics=['/tf_static','/tf'],start_time=rospy.Time.from_sec(beg-65),end_time=rospy.Time.from_sec(end+1)):
   for tr in m.transforms:
    if (tr.header.frame_id,tr.child_frame_id) not in (('world','map'),('map','camera_init'),('camera_init','body'),('body','livox_frame')):continue
    if t=='/tf_static':statics[(tr.header.frame_id,tr.child_frame_id)]=tr
    elif beg-2< tr.header.stamp.to_sec() < end+1:dyn.append((tr.header.stamp.to_sec(),tr))
for f in sorted(run.glob('geometry_*.bag')):
 with rosbag.Bag(str(f)) as b:
  for t,m,bt in b.read_messages(topics=['/velodyne_points'],start_time=rospy.Time.from_sec(beg),end_time=rospy.Time.from_sec(end)):
   frames.append((bt,m))
dyn.sort(key=lambda a:a[0]);frames.sort(key=lambda a:a[0].to_sec())
assert len(statics)==3 and len(dyn)>200 and len(frames)>300
def popen(cmd,name):
 f=open('/tmp/remani_1124_tracker_'+mode+'_'+name+'.log','w');handles.append(f);p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);procs.append(p);return p
def wt(fn,seconds):
 endwall=time.monotonic()+seconds
 while not fn():
  if time.monotonic()>endwall: raise RuntimeError('wait failed: '+str(fn))
  time.sleep(.02)
def circ(k,msg):
 rawstats.setdefault(k,[]).append([rospy.get_time(),msg.data])
def dyn_cb(m):
 groups=collections.defaultdict(list)
 for pt in point_cloud2.read_points(m,field_names=('x','y','z','vx','vy','vz','confidence','track_id'),skip_nans=True):
  groups[int(pt[7])].append(pt[:7])
 targets=[]
 for id_,p in groups.items():
  p=np.asarray(p); targets.append({'id':id_,'centroid_xyz':p[:,:3].mean(0).tolist(),'velocity':p[0,3:6].tolist(),'confidence':float(p[0,6]),'points':len(p)})
 points.append({'stamp':m.header.stamp.to_sec(),'targets':targets,'points':m.width*m.height})
def record_log(m):
 if m.name=='/dynamic_obstacle_tracker' and m.level>=4: logs.append([m.header.stamp.to_sec(),m.msg])
try:
 with socket.socket() as probe:
  assert probe.connect_ex(('127.0.0.1',port))!=0
 p=popen(['roscore','-p',str(port)],'master')
 def master_up():
  try:return master.getPid('/isolated_trial_probe')[0]==1
  except OSError:return False
 wt(master_up,7)
 config=roslaunch.config.load_config_default([(str(root/'src/mm_remani/launch/exp0_real.launch'),['enable_dynamic_avoidance:=true','enable_rviz:=false'])],None,verbose=False)
 param={k[len('/dynamic_obstacle_tracker/'):]:v.value for k,v in config.params.items() if k.startswith('/dynamic_obstacle_tracker/')}
 assert param['world_frame']=='world' and not param['require_static_map'] and param['input_topic']=='/velodyne_points'
 if mode in ('range3','r3c22','r3c24'):param['maximum_range']=3.0
 if mode=='r3c22':param['cluster_tolerance']=.22
 if mode=='r3c24':param['cluster_tolerance']=.24
 if mode=='r35v12c24':param.update(maximum_range=3.5,voxel_leaf_size=.12,cluster_tolerance=.24)
 if mode in ('preobserved','bootprior'):param['require_static_map']=True;param['static_map_topic']='/isolated_tracker_background'
 rospy.set_param('/use_sim_time',True);rospy.set_param('/dynamic_obstacle_tracker',param)
 rospy.init_node('offline_tracker_inputs',disable_signals=True)
 clock=rospy.Publisher('/clock',Clock,queue_size=10,latch=True,tcp_nodelay=True)
 tfpub=rospy.Publisher('/tf',TFMessage,queue_size=10,tcp_nodelay=True)
 static=rospy.Publisher('/tf_static',TFMessage,queue_size=1,latch=True)
 cloud=rospy.Publisher('/velodyne_points',PointCloud2,queue_size=1,tcp_nodelay=True)
 subs=[rospy.Subscriber('/dynamic_points',PointCloud2,dyn_cb,queue_size=40),rospy.Subscriber('/rosout',Log,record_log,queue_size=100)]
 for k,ty in [('perception_healthy',Bool),('residual_point_count',Int32),('perception_health_state',Int32),('cluster_count',Int32),('motion_qualified_track_count',Int32),('processing_ms',Float64)]:
  subs.append(rospy.Subscriber('/dynamic_obstacle_tracker/'+k,ty,lambda m,k=k:circ(k,m),queue_size=64,tcp_nodelay=True))
 clock.publish(Clock(rospy.Time.from_sec(beg-.25)))
 static.publish(TFMessage(list(statics.values())))
 node=popen([str(root/'devel/lib/mm_remani/dynamic_obstacle_tracker_node'),'__name:=dynamic_obstacle_tracker'],'node')
 wt(lambda:cloud.get_num_connections()>0 and tfpub.get_num_connections()>0 and clock.get_num_connections()>0,7)
 time.sleep(.2)
 if mode in ('preobserved','bootprior'):
  fmap=rospy.Publisher('/isolated_tracker_background',PointCloud2,queue_size=1,latch=True)
  wt(lambda:fmap.get_num_connections()>0,5)
  coords=np.load('/tmp/remani_tracker_bootprior_1124.npy' if mode=='bootprior' else '/tmp/remani_tracker_prior_1124.npy')
  fmap.publish(point_cloud2.create_cloud_xyz32(Header(stamp=rospy.Time.from_sec(beg-.25),frame_id='world'),coords.tolist()))
  time.sleep(.3)
 allow={'/rosout','/offline_tracker_inputs','/dynamic_obstacle_tracker'}
 names={n for _,ns in sum(master.getSystemState('/offline_tracker_inputs')[2][:2],[]) for n in ns}
 assert names==allow,names
 j=0;wall=time.monotonic();start=frames[0][0].to_sec()
 for i,(bt,m) in enumerate(frames):
  now=bt.to_sec();batch=[]
  while j<len(dyn) and dyn[j][0]<now+.20:
   batch.append(dyn[j][1]);j+=1
  if batch:tfpub.publish(TFMessage(batch))
  clock.publish(Clock(bt))
  time.sleep(.015)
  cloud.publish(m)
  if i==49 or i==170:
   rv=[z[1] for z in rawstats.get('residual_point_count',[])];print(mode,'frames',i+1,'residual',min(rv,default=0), max(rv,default=0),'outputs',len(points),sum(z['points']>0 for z in points),flush=True)
  time.sleep(max(0.,wall+now-start+.085-time.monotonic()))
 time.sleep(.2)
 residual=[v for _,v in rawstats.get('residual_point_count',[])];assert len(residual)>=len(frames)-2,(len(residual),len(frames),logs[-5:])
 result={'mode':mode,'source':'/velodyne_points from recorded hardware; three recorded static TF edges and camera_init/body at header times supplied 200ms early for exact TF lookup; /clock follows bag receipt time; gaze, planning, hardware & command code not launched','isolated_master':os.environ['ROS_MASTER_URI'],'nodes':sorted(names),'window_bag_receipt':[fmt(start),fmt(frames[-1][0].to_sec())],'input_frames':len(frames),'processed_residual_diagnostics':len(residual),'residual_range':[min(residual),max(residual)],'residual_median':float(np.median(residual)),'over_residual_limit':sum(v>param['maximum_residual_points'] for v in residual),'healthy_messages_true':sum(bool(v) for _,v in rawstats.get('perception_healthy',[])),'published_dynamic_frames':len(points),'nonempty_dynamic_frames':sum(z['points']>0 for z in points),'first_scans_with_points':[z for z in points if z['points']>0][:1],'last_scans_with_points':[z for z in points if z['points']>0][-1:],'params':param,'notes':'Rate follows recorded interframe wall time (not a latency benchmark); nonempty cloud may contain multiple targets, velocities require track-level checking.'}
 (out/(mode+'_summary.json')).write_text(json.dumps(result,indent=2)+'\n')
 (out/(mode+'_sampling.json')).write_text(json.dumps({'metrics':rawstats,'point_frames':points,'warnings':logs},separators=(',',':'))+'\n')
 print('complete',mode,len(frames),len(residual),result['over_residual_limit'],result['published_dynamic_frames'],result['nonempty_dynamic_frames'],flush=True)
finally:
 try:rospy.signal_shutdown('finished offline input replay')
 except Exception:pass
 for p in reversed(procs):
  if p.poll() is None:
   os.killpg(p.pid,signal.SIGINT)
   try:p.wait(timeout=5)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=3)
 for f in handles:f.close()

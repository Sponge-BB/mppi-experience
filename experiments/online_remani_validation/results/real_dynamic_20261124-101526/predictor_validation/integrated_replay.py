import collections, datetime as dt, json, os, socket, signal, subprocess, time, xmlrpc.client
from pathlib import Path

workspace = Path('/home/h/remani_ws')
run = workspace / 'experiments/online_remani_validation/results/real_dynamic_20261124-101526'
output = run / 'predictor_validation'
port = 17650
os.environ.update(ROS_MASTER_URI='http://127.0.0.1:'+str(port), ROS_IP='127.0.0.1', ROS_HOSTNAME='127.0.0.1',
                  ROS_LOG_DIR='/tmp/remani_1124_integrated_logs', ROS_HOME='/tmp/remani_1124_integrated_home')
import numpy as np
import rosbag, rospy, roslaunch
from rospy.numpy_msg import numpy_msg
from sensor_msgs.msg import PointCloud2, JointState
from sensor_msgs import point_cloud2
from std_msgs.msg import Float64MultiArray, Int32
from nav_msgs.msg import Odometry
from tf2_msgs.msg import TFMessage
from rosgraph_msgs.msg import Clock

def sec(s):
    return dt.datetime.fromisoformat('2026-11-24T'+s+'+08:00').timestamp()
def fmt(t):
    return dt.datetime.fromtimestamp(t).strftime('%H:%M:%S.%f')[:-3]
begin, end = sec('10:20:34'), sec('10:21:11')
input_types = {'/velodyne_points':PointCloud2, '/velodyne_points_mapping':PointCloud2, '/odom':Odometry, '/mm/joint_states':JointState}
statics, transforms, events = {}, [], []
for group, topics in [('core',['/tf_static','/tf','/odom','/mm/joint_states']),('geometry',['/velodyne_points','/velodyne_points_mapping'])]:
    for file in sorted(run.glob(group+'_*.bag')):
        with rosbag.Bag(str(file)) as bag:
            for topic, msg, recorded in bag.read_messages(topics=topics, start_time=rospy.Time.from_sec(begin-(66 if group=='core' else 0)), end_time=rospy.Time.from_sec(end+(1 if group=='core' else 0))):
                if topic=='/tf_static':
                    for tf in msg.transforms: statics[tf.header.frame_id,tf.child_frame_id]=tf
                elif topic=='/tf':
                    for tf in msg.transforms:
                        if begin-2 < tf.header.stamp.to_sec() < end+1:
                            transforms.append((tf.header.stamp.to_sec(),tf))
                elif begin <= recorded.to_sec() < end:
                    events.append((recorded.to_sec(), topic, msg))
transforms.sort(key=lambda x:x[0])
events.sort(key=lambda x:x[0])
print('inputs',dict(collections.Counter(a[1] for a in events)), len(statics),len(transforms),flush=True)
master=xmlrpc.client.ServerProxy(os.environ['ROS_MASTER_URI'])
processes=[]
handles=[]
def launch(command, name):
    f=open('/tmp/remani_1124_integration_'+name+'.log','w');handles.append(f)
    process=subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT,start_new_session=True)
    processes.append(process)
    return process
def wait(fn, timeout=12):
    until=time.monotonic()+timeout
    while True:
        try:
            if fn(): return
        except OSError: pass
        if time.monotonic()>until: raise RuntimeError('failed waiting for '+str(fn))
        time.sleep(.025)
snapshots=[]
upstream=[]
full=[]
rawlog=open(str(output/'full_points_samples.jsonl'),'w')
def cloud_callback(m):
    stamp=m.header.stamp.to_sec()
    upstream.append((stamp,m.width*m.height))
    if not m.width or not any(lo<=stamp<=hi for lo,hi in [(sec('10:20:49'),sec('10:20:52')), (sec('10:21:03'),sec('10:21:06'))]):return
    data=list(point_cloud2.read_points(m, field_names=('x','y','z','vx','vy','vz','confidence','track_id'), skip_nans=True))
    row={'stamp':stamp,'clock':fmt(stamp),'frame':m.header.frame_id,'points':data}
    rawlog.write(json.dumps(row)+'\n'); rawlog.flush()
    full.append(row)

def snapshot_callback(m):
    if len(m.data)<32:return
    h=m.data[:32].tolist(); nd,nb=int(h[13]),int(h[12])
    offset=32+7*nb
    pts=m.data[offset:offset+7*nd].reshape((-1,7))
    snapshots.append({'clock':rospy.get_time(),'header':h,'points_in_wire':len(pts),'max_speed':float(np.linalg.norm(pts[:,3:6],axis=1).max()) if nd else 0,'track_ids':np.unique(pts[:,6]).tolist() if nd else []})
try:
    with socket.socket() as s:
        assert s.connect_ex(('127.0.0.1',port))!=0
    launch(['roscore','-p',str(port)],'master')
    wait(lambda:master.getPid('/trial')[0]==1)
    cfg=roslaunch.config.load_config_default([(str(workspace/'src/mm_remani/launch/exp0_real_predict.launch'),[])],None,verbose=False)
    chosen=['dynamic_obstacle_tracker','remani_planner_node']
    rospy.set_param('/use_sim_time',True)
    for name in chosen:
        for key,param in cfg.params.items():
            if key.startswith('/'+name+'/'):rospy.set_param(key,param.value)
    assert rospy.get_param('/dynamic_obstacle_tracker/maximum_range')==3. and rospy.get_param('/dynamic_obstacle_tracker/cluster_tolerance')==.24
    assert rospy.get_param('/remani_planner_node/dynamic_point_flow/enable') and rospy.get_param('/remani_planner_node/mppi/enable')
    rospy.init_node('integrated_evidence_inputs',disable_signals=True)
    clock=rospy.Publisher('/clock',Clock,queue_size=32,latch=True,tcp_nodelay=True)
    tfpub=rospy.Publisher('/tf',TFMessage,queue_size=8,tcp_nodelay=True)
    static=rospy.Publisher('/tf_static',TFMessage,queue_size=1,latch=True)
    pubs={k:rospy.Publisher(k,kind, queue_size=20,tcp_nodelay=True) for k,kind in input_types.items()}
    subs=[rospy.Subscriber('/dynamic_points',PointCloud2,cloud_callback,queue_size=50),rospy.Subscriber('/mppi/collision_snapshot',numpy_msg(Float64MultiArray),snapshot_callback,queue_size=12,buff_size=8*1024*1024,tcp_nodelay=True)]
    static.publish(TFMessage(list(statics.values())))
    clock.publish(Clock(rospy.Time.from_sec(begin-2)))
    for n in cfg.nodes:
        if n.name in chosen:
            cmd=[str(workspace/'devel/lib'/n.package/n.type),'__name:='+n.name]+[':='.join(pair) for pair in n.remap_args]
            launch(cmd,n.name)
    for i in range(40):
        clock.publish(Clock(rospy.Time.from_sec(begin-2+.04*i)))
        time.sleep(.045)
    wait(lambda:all(p.get_num_connections()>0 for p in pubs.values()) and subs[1].get_num_connections()>0)
    state=master.getSystemState('/trial')[2]
    names={n for _,ns in (state[0]+state[1]) for n in ns}
    assert names=={'/rosout','/integrated_evidence_inputs','/remani_planner_node','/dynamic_obstacle_tracker'},names
    print('nodes',names,'subscribers',[(k,p.get_num_connections()) for k,p in pubs.items()],flush=True)
    j=0
    start=time.monotonic()
    for t,topic,msg in events:
        until=start+t-begin
        if (delay:=until-time.monotonic())>0:
            time.sleep(delay)
        batch=[]
        while j<len(transforms) and transforms[j][0] < t+.20:
            batch.append(transforms[j][1]);j+=1
        if batch:tfpub.publish(TFMessage(batch))
        clock.publish(Clock(rospy.Time.from_sec(t)))
        pubs[topic].publish(msg)
    time.sleep(.3)
    for filename,obj in [('integrated_snapshot_headers.json',snapshots),('full_points_samples.json',{'fields':['x','y','z','vx','vy','vz','confidence','track_id'],'frames':full})]:
        (output/filename).write_text(json.dumps(obj,separators=(',',':'))+'\n')
    def report(a,b):
        kept=[r for r in snapshots if a<=r['clock']<b]
        nonempty=[r for r in kept if r['header'][13]>0]
        return dict(window=[fmt(a),fmt(b)], snapshots=len(kept), dynamic_enabled=sum(r['header'][28]==1 for r in kept),valid_dynamic=sum(r['header'][19]==1 for r in kept),nonempty=len(nonempty),nonempty_and_map_snapshot_valid=sum(r['header'][4]==1 for r in nonempty),distinct_nonempty_source_frames=len({ r['header'][18] for r in nonempty }),max_points=max((r['header'][13] for r in nonempty),default=0),max_speed=max((r['max_speed'] for r in nonempty),default=0),first_nonempty=fmt(nonempty[0]['clock']) if nonempty else None)
    summary={'launch':'exp0_real_predict.launch (private parameter namespaces + remaps of only planner and tracker)','master':os.environ['ROS_MASTER_URI'],'registered_nodes':sorted(names),'topics_to_replay':dict(collections.Counter(a[1] for a in events)),'upstream_dynamic_point_messages':len(upstream),'upstream_nonempty_frames':sum(n>0 for _,n in upstream),'clock':'Recorded observation topic bag times, ~1x wall speed; original TF prefilled 0.2s. No command, goal, trajectory, precomputed forecast, precomputed map or snapshot was replayed.','results':[report(begin,end),report(sec('10:20:49'),sec('10:20:51.156')),report(sec('10:20:50'),sec('10:21:07')),report(sec('10:21:02.044'),sec('10:21:07.044'))]}
    (output/'integrated_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)
finally:
    rospy.signal_shutdown('integration evidence replay finished')
    for p in reversed(processes):
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGINT)
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=4)
    for f in handles:f.close()
    rawlog.close()

"""Replay the afternoon tracker inputs and recorded TF on a loopback-only master."""
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import socket
import subprocess
import tempfile
import time
import xmlrpc.client

import numpy as np

out = Path(__file__).resolve().parent
run = out.parent
active_only = '--active-session' in sys.argv
if active_only:
    out = out/'active_session'
    out.mkdir(exist_ok=True)
root = Path('/home/h/remani_ws')
port = 17692 if active_only else 17691
base = Path(tempfile.mkdtemp(prefix='remani_forecast_ab_'))
os.environ.update(ROS_MASTER_URI=f'http://127.0.0.1:{port}', ROS_IP='127.0.0.1',
                  ROS_HOSTNAME='127.0.0.1', ROS_LOG_DIR=str(base/'logs'), ROS_HOME=str(base/'home'))
import rosbag
import rospy
from rosgraph_msgs.msg import Clock, Log
from sensor_msgs import point_cloud2
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Int32, Bool, Float64
from tf2_msgs.msg import TFMessage

def fmt(t):
    return datetime.fromtimestamp(t).strftime('%H:%M:%S.%f')[:-3]

def wait(f, timeout=6):
    start = time.monotonic()
    while True:
        try:
            if f():
                return True
        except OSError:
            pass
        if time.monotonic()-start > timeout:
            return False
        time.sleep(.005)

static, dynamic, clouds = {}, [], []
truth = defaultdict(list)
for path in sorted(run.glob('core_*.bag')):
    with rosbag.Bag(str(path)) as bag:
        for topic, msg, rec in bag.read_messages(topics=['/tf_static','/tf','/dynamic_points',
                    '/dynamic_obstacle_tracker/residual_point_count','/dynamic_obstacle_tracker/processing_ms']):
            if topic.startswith('/tf'):
                for tr in msg.transforms:
                    edge = (tr.header.frame_id,tr.child_frame_id)
                    if edge not in {('world','map'),('map','camera_init'),('camera_init','body'),('body','livox_frame')}:
                        continue
                    if topic=='/tf_static':
                        static[edge] = tr
                    else:
                        dynamic.append((tr.header.stamp.to_sec(),tr))
            elif topic=='/dynamic_points':
                truth[topic].append((msg.header.stamp.to_nsec(),msg.width))
            else:
                truth[topic].append((rec.to_sec(),msg.data))
for path in sorted(run.glob('geometry_*.bag')):
    with rosbag.Bag(str(path)) as bag:
        clouds.extend((rec,msg) for _,msg,rec in bag.read_messages(topics=['/velodyne_points']))
dynamic.sort(key=lambda x:x[0])
clouds.sort(key=lambda x:x[0].to_nsec())
if active_only:
    last_start=datetime.fromisoformat('2026-11-24T14:54:25.086+08:00').timestamp()
    clouds=[(rt,m) for rt,m in clouds if rt.to_sec()>=last_start]
    dynamic=[(t,tr) for t,tr in dynamic if t>=last_start-2]
    for topic in truth:
        truth[topic]=[(t,m) for t,m in truth[topic] if (t*1e-9 if topic=='/dynamic_points' else t)>=last_start]
assert len(static)==3 and len(clouds)>1100
print('input', len(clouds),len(dynamic),fmt(clouds[0][0].to_sec()),fmt(clouds[-1][0].to_sec()),flush=True)
master=xmlrpc.client.ServerProxy(os.environ['ROS_MASTER_URI'])
procs=[]; files=[]
def spawn(command,name):
    f=(base/(name+'.log')).open('w');files.append(f)
    p=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);procs.append(p)
    return p

limits=(800,900)
metrics={k:defaultdict(list) for k in limits}
outs={k:{} for k in limits}
logs={k:[] for k in limits}
def point_cb(m,k):
    tg=defaultdict(list)
    for row in point_cloud2.read_points(m,field_names=('x','y','z','vx','vy','vz','confidence','track_id')):
        tg[int(row[-1])].append(row)
    arr=[]
    for id,pts in tg.items():
        a=np.asarray(pts)
        arr.append(dict(id=id, count=len(a), xyz=a[:,:3].mean(axis=0).tolist(), v=a[0,3:6].tolist(), conf=float(a[0,6])))
    outs[k][m.header.stamp.to_nsec()]=arr
def diag(msg,k,tag):
    metrics[k][tag].append([rospy.Time.now().to_nsec(), msg.data])
def log_cb(m):
    for k in limits:
        if m.name==f'/tracker{k}' and m.level>=4:
            logs[k].append((rospy.Time.now().to_nsec(),m.msg))
params=json.loads((run/'quality_params_0019.json').read_text())['params']['/dynamic_obstacle_tracker']
assert params['maximum_residual_points']==800 and params['maximum_range']==3
node=root/'devel/lib/mm_remani/dynamic_obstacle_tracker_node'
try:
    with socket.socket() as s:
        assert s.connect_ex(('127.0.0.1',port))!=0
    spawn(['roscore','-p',str(port)],'core')
    assert wait(lambda:master.getPid('/ab_readback')[0]==1)
    rospy.set_param('/use_sim_time',True)
    rospy.init_node('afternoon_ab_inputs',disable_signals=True)
    clock=rospy.Publisher('/clock',Clock,queue_size=16,latch=True,tcp_nodelay=True)
    tf=rospy.Publisher('/tf',TFMessage,queue_size=16,tcp_nodelay=True)
    ts=rospy.Publisher('/tf_static',TFMessage,queue_size=1,latch=True)
    cloud=rospy.Publisher('/velodyne_points',PointCloud2,queue_size=5,tcp_nodelay=True)
    ts.publish(TFMessage(list(static.values())))
    clock.publish(Clock(rospy.Time.from_sec(clouds[0][0].to_sec()-.5)))
    subscriptions=[rospy.Subscriber('/rosout',Log,log_cb,queue_size=128)]
    for k in limits:
        nm=f'/tracker{k}'
        rospy.set_param(nm,dict(params,maximum_residual_points=k))
        subscriptions.append(rospy.Subscriber(f'/observations{k}',PointCloud2,point_cb,k,queue_size=128,tcp_nodelay=True))
        for tag,kind in [('residual_point_count',Int32),('perception_healthy',Bool),
                         ('motion_qualified_track_count',Int32),('processing_ms',Float64)]:
            subscriptions.append(rospy.Subscriber(nm+'/'+tag,kind,lambda m,k=k,tag=tag:diag(m,k,tag),queue_size=128,tcp_nodelay=True))
        spawn([str(node),'__name:='+nm[1:],f'/dynamic_points:=/observations{k}'],nm[1:])
    assert wait(lambda:tf.get_num_connections()==2 and cloud.get_num_connections()==2 and all(s.get_num_connections()>0 for s in subscriptions[1:]))
    names={n for g in master.getSystemState('/ab_readback')[2] for _,nodes in g for n in nodes}
    assert names=={'/rosout','/afternoon_ab_inputs','/tracker800','/tracker900'},names
    time.sleep(.10)
    j=0
    missing_ack=[]
    for i,(rec,msg) in enumerate(clouds):
        now=rec.to_sec()
        batch=[]
        while j<len(dynamic) and dynamic[j][0]<=now+.25:
            batch.append(dynamic[j][1]);j+=1
        since=[len(metrics[k]['residual_point_count']) for k in limits]
        if batch:
            tf.publish(TFMessage(batch))
        clock.publish(Clock(rec))
        time.sleep(.004)
        cloud.publish(msg)
        if not wait(lambda:all(len(metrics[k]['residual_point_count'])>before for k,before in zip(limits,since)),.14):
            missing_ack.append(i)
        time.sleep(.002)
        if i%300==299:
            print('frames',i+1,'outputs',[(k,len(outs[k]),sum(bool(ts) for ts in outs[k].values())) for k in limits], 'missed',len(missing_ack),flush=True)
    time.sleep(.2)
    result=dict(source='/velodyne_points and exact original TF, source stamp and clock at recorded arrival; transform availability prefilled 250ms. All sensor frames from run; two isolated native trackers (no hardware/planner/controller), input processed faster than wall time with per-frame ack; timing is tracker processing only.',master=os.environ['ROS_MASTER_URI'],nodes=sorted(names),
                working_binary_sha256=hashlib.sha256(node.read_bytes()).hexdigest(),runtime_params_file='quality_params_0019.json',
                source_frames=len(clouds),window=list(map(fmt,[clouds[0][0].to_sec(),clouds[-1][0].to_sec()])),missing_ack_indices=missing_ack,limits={},source_limit=800)
    cut=datetime.fromisoformat('2026-11-24T14:55:12.799+08:00').timestamp()
    cut_ns=next(msg.header.stamp.to_nsec() for rec,msg in clouds if rec.to_sec()>cut-.03)
    result['source_session']='last recorded tracker startup before all four goals' if active_only else 'all three recorded tracker startups replayed as one continuous tracker'
    result['window_after_first_rejection_first_header']=fmt(cut_ns*1e-9)
    for k in limits:
        resid=[(t,v) for t,v in metrics[k]['residual_point_count']]
        recorded_resid=[v for _,v in truth['/dynamic_obstacle_tracker/residual_point_count']]
        rr=[v for _,v in resid]
        counts=Counter(a['id'] for groups in outs[k].values() for a in groups)
        ms=np.asarray([x for _,x in metrics[k]['processing_ms']])
        kwargs={}
        if len(rr)==len(recorded_resid):
            kwargs['identical_residual_point_counts_to_hardware']=sum(a==b for a,b in zip(rr,recorded_resid))
        sets=set(outs[k]); actual={s for s,_ in truth['/dynamic_points']}
        late={s:v for s,v in outs[k].items() if s>=cut_ns}
        r=dict(processed=len(rr),range=[min(rr),max(rr)],over_limit=sum(x>k for x in rr),
               emitted=len(sets),nonempty=sum(bool(v) for v in outs[k].values()), distinct_emitted_track_ids=len(counts),
               per_id_count=counts, first_nonempty=next((fmt(s*1e-9) for s,a in outs[k].items() if a),None),
               after_reset_emitted=len(late),after_reset_nonempty=sum(bool(v) for v in late.values()),
               number_with_motion_qualified=sum(v>0 for _,v in metrics[k]['motion_qualified_track_count']),
               processing_ms_count=len(ms),processing_ms_median_p95_max=np.percentile(ms,[50,95,100]).tolist(),
               hardware_output_shared_stamps=len(sets&actual),hardware_output_only=len(actual-sets),
               replica_output_only=len(sets-actual),**kwargs)
        result['limits'][k]=r
        (out/f'trace_{k}.json').write_text(json.dumps(dict(diagnostics=metrics[k],outputs=outs[k],warnings=logs[k]),
                                                      separators=(',',':'))+'\n')
    result['hardware_recorded']={'residual_diagnostics':len(truth['/dynamic_obstacle_tracker/residual_point_count']),
              'outputs':len(truth['/dynamic_points']),'nonempty':sum(v>0 for _,v in truth['/dynamic_points'])}
    (out/'replay_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=1),flush=True)
finally:
    try:rospy.signal_shutdown('ab completed')
    except Exception:pass
    for p in reversed(procs):
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGINT)
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=4)
    for f in files:f.close()

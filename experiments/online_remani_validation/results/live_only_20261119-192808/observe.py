"""Read-only ROS master inspection + native rosbag recorder (no actuator publishers)."""
import datetime,json,os,signal,socket,subprocess,time,xmlrpc.client
from pathlib import Path
out=Path(__file__).resolve().parent
topics='/move_base_simple/goal /planning/trajectory /planning/start /planning/finish /planning/safety_speed_limit /planning/mppi_base_obstruction /planning/mppi_refresh_request /mm_controller_node/trajectory_progress /mppi/status /cmd_vel /odom /joint_states_single /joint_ctrl_single /piper_execution_state /tracking_fault /map_generator/map_state /rosout_agg'.split()
params=['/run_id','/remani_planner_node/grid_map/live_only_startup','/remani_planner_node/grid_map/incremental_esdf','/remani_planner_node/grid_map/use_global_map','/remani_planner_node/grid_map/fuse_global_map','/remani_planner_node/grid_map/use_load_map','/remani_planner_node/fsm/global_plan','/remani_planner_node/dynamic_point_flow/enable','/whole_body_mppi/rate_hz','/whole_body_mppi/deadline_s','/whole_body_mppi/horizon','/whole_body_mppi/joint_feedback_max_age','/whole_body_mppi/execute']
master_uri=os.environ['ROS_MASTER_URI'];socket.setdefaulttimeout(2.);master=xmlrpc.client.ServerProxy(master_uri)
env=os.environ.copy();env.pop('ROS_HOSTNAME',None)
name='/record_live_only_20261119_192808';source='/readonly_live_only_monitor'
stop=False
def stopping(*_):
 global stop
 stop=True
signal.signal(signal.SIGINT,stopping);signal.signal(signal.SIGTERM,stopping)
def save(label,value):
 tmp=out/(label+'.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');tmp.replace(out/(label+'.json'))
def snapshot(pub,sub):
 nodes=sorted({i for _,ns in pub for i in ns})
 actual={k:r[2] if r[0]==1 else None for k in params for r in [master.getParam(source,k)]}
 return dict(wall=time.time(),parameters=actual,actual_nodes=nodes,prior_topics={t:ns for t,ns in pub if 'global_map' in t or 'global_cloud' in t},prior_subscriptions={t:ns for t,ns in sub if ('global_cloud' in t or 'global_map' in t)},small_topic_pubs={t:dict(pub).get(t,[]) for t in topics},bag_subscriptions=[t for t,ns in sub if name in ns])
beg=time.monotonic();run=None;child=None;part=len(list(out.glob('core_*.bag')));started=None;seen=None;missing=None;last_actual=0;signal_reason=None;st={}
def close():
 global child
 if child is not None and child.poll() is None:
  child.send_signal(signal.SIGINT)
  try:child.wait(12)
  except subprocess.TimeoutExpired:pass
 if child is not None and child.poll() is None:raise RuntimeError('recorder did not close; leaving it intact')
 child=None
save('start',dict(pid=os.getpid(),master=master_uri,local_ip=env.get('ROS_IP'),topics=topics,includes_full_clouds=False,includes_full_esdf=False,actuator_publications=False,wall=time.time(),cap_MiB=128))
try:
 while not stop and time.monotonic()-beg < 7200:
  now=time.monotonic();st=dict(wall=time.time(),pid=os.getpid(),phase='waiting_for_master',goal_receipt_not_inferred=True)
  try:
   code,_,state=master.getSystemState(source)
   if code!=1:raise ValueError('master returned '+str(code))
   code,_,run_now=master.getParam(source,'/run_id')
   if code!=1:run_now='unknown_run'
   pub,sub,_=state
   if child is not None and child.poll() is not None:signal_reason='bag_closed_or_size_limit';break
   if run_now!=run or child is None:
    close();part+=1;run=run_now;started=now
    bag=out/('core_%02d.bag'%part)
    with (out/'recorder.log').open('ab',buffering=0) as log:
     child=subprocess.Popen(['/opt/ros/noetic/lib/rosbag/record','--lz4','--buffsize=8','--chunksize=128','--size=128','--min-space=2G','--tcpnodelay','-O',str(bag),*topics,'__name:='+name[1:]],env=env,stdout=log,stderr=log,start_new_session=True)
   active=bool(dict(pub).get('/mppi/status') and dict(pub).get('/odom'))
   if active:
    if seen is None or now-last_actual>=45: save('actual',snapshot(pub,sub));last_actual=now
    seen=now
   if seen is not None and now-seen>60:signal_reason='robot_publishers_gone_60s';break
   registered=[t for t,ns in sub if name in ns]
   st.update(phase='robot_topics_advertised' if active else 'awaiting_robot_publishers',master_run=run,bag_pid=child.pid,registered=registered,publishers={t:dict(pub).get(t,[]) for t in topics},segment=part)
   if registered:
    try:
     uri=master.lookupNode(source,name)[2];st['recorder_bus']=xmlrpc.client.ServerProxy(uri).getBusInfo(source)[2]
    except (xmlrpc.client.Error,OSError,ValueError):pass
   if (out/'actual.json').exists() is False and not (out/'prelaunch.json').exists():save('prelaunch',snapshot(pub,sub))
   if sum(p.stat().st_size for p in out.glob('core*bag*'))>=128*1024**2:signal_reason='total_file_limit';break
  except (xmlrpc.client.Error,OSError,ValueError) as e:st['master_error']=str(e)
  if (out/'STOP').exists():signal_reason='stop_marker';break
  save('status',st);time.sleep(3)
finally:
 close();save('closed',dict(wall=time.time(),reason=signal_reason or ('signal' if stop else 'two_hour_limit'),bags={p.name:p.stat().st_size for p in out.glob('*.bag*')},last_status=st))

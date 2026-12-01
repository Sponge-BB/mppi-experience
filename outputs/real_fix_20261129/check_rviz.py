import os, shutil, signal, subprocess, sys, time, yaml, json, xmlrpc.client
from pathlib import Path
from tempfile import TemporaryDirectory
ws=Path('/home/h/remani_ws')
out=ws/'outputs/real_fix_20261129'
base=os.environ.copy()
base.update(ROS_MASTER_URI='http://127.0.0.1:12489',ROS_IP='127.0.0.1',ROS_HOSTNAME='127.0.0.1',ROS_HOME='/tmp/remani29-ros-display',ROS_LOG_DIR='/tmp/remani29-ros-display/log',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LIBGL_ALWAYS_SOFTWARE='1',QT_X11_NO_MITSHM='1')
procs=[]
def start(tag,argv):
 f=open(out/('test_'+tag+'.log'),'w')
 p=subprocess.Popen(argv,env=base,cwd=ws,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 procs.append(p)
 return p
def wait_for(check,seconds):
 until=time.monotonic()+seconds
 while time.monotonic()<until:
  for proc in procs:
   if proc.poll() is not None: raise RuntimeError(str(proc.args)+' exit '+str(proc.returncode))
  try:
   r=check()
   if r:return r
  except (ConnectionError,FileNotFoundError):pass
  time.sleep(.25)
 raise RuntimeError('Timeout '+str(check))
try:
 # Xvfb is extracted from a distribution package in /tmp; there is no physical display.
 base['DISPLAY']=':93'
 xvfb=os.environ.get('XVFB') or shutil.which('Xvfb') or '/tmp/remani29-xvfb/pkg/usr/bin/Xvfb'
 xp=start('xvfb',[xvfb,':93','-screen','0','1440x900x24','-nolisten','tcp','-noreset'])
 core=start('master',['roscore','-p','12489'])
 master=xmlrpc.client.ServerProxy(base['ROS_MASTER_URI'])
 wait_for(lambda: master.getPid('/display_test')[0]==1,15)
 start('rviz',['roslaunch','--wait','mm_remani','exp0_real_predict_rviz.launch','profile_cache:=/tmp/remani29-ros-display/rviz-smoke.rviz'])
 time.sleep(1)
 assert not master.hasParam('/display_test','/remani_rviz/real_predict_profile')[2]
 start('fixture',['/usr/bin/python3','-B',str(out/'rviz_fixture.py')])
 wait_for(lambda:master.hasParam('/display_test','/remani_rviz/real_predict_profile')[2],12)
 start('renderer',['rosrun','mm_remani','mppi_prediction_visualizer.py'])
 wait_for(lambda:'READY' in (out/'test_fixture.log').read_text(),70)
 def subs():return dict(master.getSystemState('/display_test')[2][1])
 wait_for(lambda:all('/real_predict_rviz' in subs().get(topic,[]) for topic in ('/dynamic_points','/mppi/search_markers','/mppi/prediction_markers')),35)
 assert '/real_predict_rviz' not in subs().get('/velodyne_points',[])
 probe="""import json,rospy
from visualization_msgs.msg import MarkerArray
from sensor_msgs.msg import PointCloud2
rospy.init_node('smoke_evidence',anonymous=True)
s=rospy.wait_for_message('/mppi/search_markers',MarkerArray,timeout=8)
d=rospy.wait_for_message('/dynamic_points',PointCloud2,timeout=5)
p=rospy.wait_for_message('/mppi/prediction_markers',MarkerArray,timeout=5)
print(json.dumps({'search':{m.ns:len(m.points) for m in s.markers},'selected':{m.ns:len(m.points) for m in p.markers},'dynamic_points':d.width}))
"""
 d=json.loads(subprocess.check_output(['/usr/bin/python3','-c',probe],env=base))
 assert all(v>0 for v in d['search'].values()) and d['selected']['mppi_selected_base'] and d['dynamic_points']
 d['rviz_subscriptions']={t:('/real_predict_rviz' in subs().get(t,[])) for t in ('/mppi/search_markers','/mppi/prediction_markers','/dynamic_points','/velodyne_points','/remani_planner_node/grid_map/esdf','/map_generator/global_cloud_viz')}
 d['display']='NUC loopback ROS master with Xvfb using the hai launch; one recorded encounter repeated for display'
 (out/'rviz_validation.json').write_text(json.dumps(d,indent=2)+'\n')
 snap="from PyQt5.QtWidgets import QApplication;import sys; app=QApplication(sys.argv); assert app.primaryScreen().grabWindow(0).save(sys.argv[1])"
 subprocess.run(['/usr/bin/python3','-c',snap,str(out/'实车录包RViz.png')],env=base,check=True)
 print(d,flush=True)
finally:
 for p in reversed(procs):
  if p.poll() is None: os.killpg(p.pid,signal.SIGINT)
 for p in reversed(procs):
  try:p.wait(4)
  except subprocess.TimeoutExpired:
   os.killpg(p.pid,signal.SIGTERM)

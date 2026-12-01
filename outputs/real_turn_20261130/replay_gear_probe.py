"""From the workspace, source devel/setup.bash then run with /usr/bin/python3. Uses loopback only."""
import os,subprocess,shlex,tempfile,time
from pathlib import Path
import xmlrpc.client,yaml,rosparam
root=Path.cwd()
evidence=root/'outputs/real_turn_20261130'
os.environ.update(ROS_MASTER_URI='http://127.0.0.1:11527',ROS_IP='127.0.0.1',ROS_HOME='/tmp/remani_turn_probe_ros')
os.environ.pop('ROS_HOSTNAME',None)
with tempfile.TemporaryDirectory() as work, (evidence/'probe_master.log').open('w') as log:
 probe=Path(work)/'gear_probe'
 flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','path_searching','pcl_conversions','cv_bridge','eigen3','ompl','roscpp'],text=True))
 subprocess.run(['c++','-std=c++14','-O0',str(evidence/'gear_probe.cpp'),'-o',str(probe),*flags],check=True)
 master=subprocess.Popen(['roscore','-p','11527'],stdout=log,stderr=subprocess.STDOUT)
 try:
  for i in range(80):
   if master.poll() is not None: raise ValueError('private master exited')
   try:
    if xmlrpc.client.ServerProxy(os.environ['ROS_MASTER_URI']).getPid('/turn_probe')[0]==1:break
   except OSError:time.sleep(.1)
  else: raise ValueError('private master timeout')
  params=yaml.safe_load((root/'outputs/moving_prefix_20261130/verified_on_2/planner_params.yaml').read_text())
  tree={}
  for name,value in params.items():
   node=tree; keys=name.strip('/').split('/')
   for key in keys[:-1]:node=node.setdefault(key,{})
   node[keys[-1]]=value
  rosparam.upload_params('/remani_planner_node',tree['remani_planner_node'])
  parent=root/'rollback/20261130-153317-short-search-continuation/files/devel/lib'
  for name in ['parent','fixed']:
   env=dict(os.environ)
   if name=='parent':env['LD_LIBRARY_PATH']=str(parent)+':'+env['LD_LIBRARY_PATH']
   cmd=subprocess.run([str(probe)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=28)
   (evidence/('probe_'+name+'.log')).write_bytes(cmd.stdout)
   rows=[l for l in cmd.stdout.decode(errors='replace').splitlines() if l.startswith('PROBE')]
   print(name,cmd.returncode,rows,flush=True)
   assert cmd.returncode==0 and len(rows)==4
   expected=[2,2,2] if name=='parent' else [3,2,2]
   assert [int(r.split('status=')[1].split()[0]) for r in rows][:3]==expected
   assert "first_gear=-1" in rows[3] and "status=2 " in rows[3]
   if name=="fixed":assert "path_segments=0 first_gear=0" in rows[0]
 finally:
  master.terminate();master.wait(timeout=8)

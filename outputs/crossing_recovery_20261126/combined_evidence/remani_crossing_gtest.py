from pathlib import Path
import os,signal,socket,subprocess,sys,time,xmlrpc.client
out=Path('/home/h/remani_ws/outputs/crossing_recovery_20261126')
os.environ.update(ROS_IP='127.0.0.1',ROS_MASTER_URI='http://127.0.0.1:11589',ROS_HOME='/tmp/remani-crossing-gtest-home')
os.environ.pop('ROS_HOSTNAME',None)
with socket.socket() as s:s.bind(('127.0.0.1',11589))
with (out/'unit_master.log').open('w') as mlog,(out/'grid_tests.log').open('w') as log:
    master=subprocess.Popen(['roscore','-p','11589'],stdout=mlog,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        uri=xmlrpc.client.ServerProxy(os.environ['ROS_MASTER_URI'])
        for _ in range(100):
            if master.poll() is not None:raise RuntimeError('private test master exited')
            try:
                if uri.getPid('/test_ready')[0]==1:break
            except OSError:time.sleep(.1)
        else:raise RuntimeError('private test master unavailable')
        status=subprocess.run(['devel/lib/plan_env/test_grid_map_parallel','--gtest_output=xml:'+str(out/'grid_tests.xml')],stdout=log,stderr=subprocess.STDOUT,timeout=110).returncode
    finally:
        os.killpg(master.pid,signal.SIGINT)
        try:master.wait(timeout=12)
        except subprocess.TimeoutExpired:
            os.killpg(master.pid,signal.SIGTERM)
            master.wait(timeout=5)
sys.exit(status)

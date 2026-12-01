#!/usr/bin/python3
"""Run a single isolated numeric trial, attach local RViz and save its view."""
import json, os, signal, subprocess, sys, time, xmlrpc.client
from pathlib import Path

root = Path('/home/h/remani_ws')
args = sys.argv[1:]
output = Path(args[args.index('--out') + 1]).resolve()
if output.exists():
    raise SystemExit('use a fresh --out directory')
env = dict(os.environ, ROS_MASTER_URI='http://127.0.0.1:11466', ROS_IP='127.0.0.1',
           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
master = xmlrpc.client.ServerProxy(env['ROS_MASTER_URI'])
render = dict(env, DISPLAY=':87', XAUTHORITY='/tmp/remani-xvfb-2308/auth',
              LIBGL_ALWAYS_SOFTWARE='1', QT_X11_NO_MITSHM='1', DISABLE_ROS1_EOL_WARNINGS='1')
display_assets = '/tmp/remani-xvfb-2308/render-assets/src'
if Path(display_assets).is_dir():
    render['ROS_PACKAGE_PATH'] = display_assets + ':' + render.get('ROS_PACKAGE_PATH', '')
run = subprocess.Popen(['/usr/bin/python3', *args], env=env)
viewer = None
log = None
shots = []
connections = {}
began = time.monotonic()
next_graph = began
try:
    while run.poll() is None:
        now = time.monotonic()
        if output.is_dir() and now >= next_graph:
            next_graph = now + 1
            try:
                pubs, subs, _ = master.getSystemState('/trial_view_check')[2]
                if viewer is None and dict(pubs).get('/clock'):
                    log = (output/'rviz.log').open('w')
                    viewer = subprocess.Popen(['/opt/ros/noetic/bin/rviz','-d',
                        str(root/'src/mm_remani/rviz/dynamic_sim.rviz'),'__name:=overnight_rviz'],
                        stdout=log, stderr=subprocess.STDOUT, env=render)
                view_topics = [k for k,ns in subs if '/overnight_rviz' in ns]
                if view_topics and (not connections or (dict(pubs).get('/sim/cmd_vel') and
                        dict(pubs).get('/sim/joint_ctrl_single'))):
                    connections = dict(view_topics=sorted(view_topics),
                        cmd_vel_publishers=dict(pubs).get('/sim/cmd_vel',[]),
                        joint_command_publishers=dict(pubs).get('/sim/joint_ctrl_single',[]),
                        hardware_publishers={k:ns for k,ns in pubs if k in
                            ('/cmd_vel','/joint_ctrl_single','/piper/enable_flag')})
            except (OSError, xmlrpc.client.Error):
                pass
        if viewer is not None and viewer.poll() is None and connections and len(shots)<2:
            scene = (output/'obstacle_appearance.json').exists()
            due = (not shots and (scene or now-began>=12)) or (shots and now-shots[-1][0]>=5)
            if due:
                dst=output/('rviz-%d.png'%(len(shots)+1))
                code='from PyQt5.QtWidgets import QApplication; import sys; app=QApplication([]); sys.exit(0 if app.primaryScreen().grabWindow(0).save(sys.argv[1]) else 1)'
                p=subprocess.run(['/usr/bin/python3','-c',code,str(dst)],env=render,stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL,timeout=6)
                if p.returncode==0: shots.append((now,dst.name))
        if now-began>230:
            run.send_signal(signal.SIGINT)
            break
        time.sleep(.22)
    run.wait(timeout=35)
finally:
    if viewer is not None and viewer.poll() is None:
        viewer.send_signal(signal.SIGINT)
        try: viewer.wait(timeout=7)
        except subprocess.TimeoutExpired: viewer.terminate(); viewer.wait(timeout=5)
    if log is not None: log.close()
    if output.exists():
        (output/'rviz-session.json').write_text(json.dumps(dict(graph=connections,
            screenshots=[name for _,name in shots],wall_s=round(time.monotonic()-began,2),
            experiment_exit=run.poll()),indent=2)+'\n')
raise SystemExit(run.returncode)

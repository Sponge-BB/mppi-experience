#!/usr/bin/python3
"""Render time-stamped native planner packets in a private Noetic RViz camera."""
import argparse
import bisect
from collections import Counter,defaultdict
import copy
import csv
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from xmlrpc.client import ServerProxy

import numpy as np
import yaml
from PIL import Image,ImageChops

sys.path.insert(0,'/home/h/remani_ws/outputs/dynamic_compare_20261125/analysis')
from planning_story import ROOT,SCENE_NAMES,Story

W,H=880,500
COLORS={'original':(.28,.44,.64,.70),'active':(.0,.33,.77,.98),'pending':(.97,.48,.03,1.),'old':(.45,.52,.60,.54),
        'past':(.02,.46,.35,1.),'global':(.2,.47,.65,.75),'search':(.93,.45,.08,.80),
        'opt':(.64,.22,.64,.85)}


def csv_rows(path):
    with path.open() as stream:return [{k:float(v) for k,v in r.items()} for r in csv.DictReader(stream)]


def visual(args,tmp):
    import rospy
    import tf.transformations as tr
    import tf2_ros
    from visualization_msgs.msg import Marker,MarkerArray
    from geometry_msgs.msg import TransformStamped,Point
    from PyQt5.QtWidgets import QApplication,QVBoxLayout,QLabel,QWidget,QDockWidget,QToolBar
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QImage
    from rviz import bindings as rviz
    story=Story(args.trial)
    states=csv_rows(args.trial/'state.csv');ts=[s['t'] for s in states]
    obstacles=defaultdict(list)
    for row in csv_rows(args.trial/'obstacles.csv'): obstacles[round(row['t'],5)].append(row)
    params=yaml.safe_load((args.trial/'parameters.yaml').read_text())
    rospy.init_node('remani_report_replay',disable_signals=True)
    robot=params['/robot_description']
    assets=Path(__file__).parent/'assets'/'src'
    if not assets.is_dir():
        assets=tmp/'display'/'src'
        (tmp/'display').mkdir()
        subprocess.run(['tar','-xzf',str(ROOT/'experiments/rviz_dynamic_sim/hai-display-deployment.tar.gz'),
                        '-C',str(assets.parent)],check=True)
    for pkg in ('my_description','velodyne_description','piper_description','mm_config'):
        robot=robot.replace('package://'+pkg+'/',(assets/pkg).as_uri()+'/')
    rospy.set_param('/robot_description',robot)
    joints=[]
    for j in ET.fromstring(robot).findall('joint'):
        o=j.find('origin');ax=j.find('axis')
        xyz=[float(x) for x in (o.get('xyz','0 0 0') if o is not None else '0 0 0').split()]
        rpy=[float(x) for x in (o.get('rpy','0 0 0') if o is not None else '0 0 0').split()]
        axis=[float(x) for x in (ax.get('xyz','1 0 0') if ax is not None else '1 0 0').split()]
        joints.append((j.get('name'),j.get('type'),j.find('parent').get('link'),j.find('child').get('link'),
                       xyz,tr.quaternion_from_euler(*rpy),axis))
    pub=rospy.Publisher('/report/planning_geometry',MarkerArray,queue_size=1,latch=True)
    broad=tf2_ros.TransformBroadcaster()
    def tfmsg(parent,child,xyz,quat,stamp):
        m=TransformStamped();m.header.frame_id=parent;m.child_frame_id=child;m.header.stamp=stamp
        m.transform.translation.x,m.transform.translation.y,m.transform.translation.z=xyz
        m.transform.rotation.x,m.transform.rotation.y,m.transform.rotation.z,m.transform.rotation.w=quat
        return m
    vm=yaml.safe_load((ROOT/'src/mm_remani/rviz/dynamic_sim.rviz').read_text())
    mgr=vm['Visualization Manager']
    ds=[d for d in mgr['Displays'] if d['Class'] in ('rviz/Grid','rviz/RobotModel')]
    for d in ds:
        if d['Class']=='rviz/Grid':d.update({'Alpha':.33,'Color':'154; 171; 177','Cell Size':.5})
        else:d['Alpha']=1.
    ds.append(dict(Class='rviz/MarkerArray',Name='Recorded REMANI planning',Enabled=True,**{'Marker Topic':'/report/planning_geometry','Queue Size':2}))
    mgr['Displays']=ds;mgr['Global Options'].update({'Frame Rate':24,'Background Color':'236; 242; 243'})

    crossing=story.scene=='single_transverse_crossing'
    if crossing:
        # Keep the whole measured path visible with an off-centre curved recovery.
        ymin=min(s['y'] for s in states);ymax=max(s['y'] for s in states)
        view_y=.5*(min(-1.65,ymin)+max(2.0,ymax))
        dist=max(6.2,1.35*(max(2.15,ymax+.35)-min(-1.85,ymin-.35)))
        focus={'X':1.65,'Y':view_y,'Z':.36}
    else:
        dist=5.12;focus={'X':1.35,'Y':.37,'Z':.42}
    mgr['Views']['Current'].update({'Distance':float(dist),'Pitch':1.025 if crossing else .86,
                                   'Yaw':(-2.20 if crossing else -1.43), 'Focal Point':focus,'Target Frame':'world'})
    vm['Panels']=[];vm['Window Geometry']={'Width':W,'Height':H}
    config=tmp/'render.rviz';config.write_text(yaml.safe_dump(vm))
    app=QApplication([]);win=QWidget();win.setWindowFlags(Qt.FramelessWindowHint)
    layout=QVBoxLayout(win);layout.setContentsMargins(0,0,0,0);layout.setSpacing(0)
    frame=rviz.VisualizationFrame();frame.setSplashPath('');frame.initialize();frame.loadDisplayConfig(str(config))
    frame.menuBar().hide();frame.statusBar().hide();frame.setHideButtonVisibility(False)
    for w in frame.findChildren(QDockWidget)+frame.findChildren(QToolBar):w.hide()
    frame.setMinimumSize(W,H);frame.setMaximumSize(W,H)
    layout.addWidget(frame);win.resize(W,H);win.move(0,0);win.show()
    def pump(sec):
        end=time.monotonic()+sec
        while time.monotonic()<end:app.processEvents();time.sleep(.005)
    def shape(ns,i,kind,color,size,position=(0.,0.,0.),points=()):
        m=Marker();m.header.frame_id='world';m.ns=ns;m.id=i;m.type=kind;m.action=0;m.pose.orientation.w=1.
        m.pose.position.x,m.pose.position.y,m.pose.position.z=position
        m.color.r,m.color.g,m.color.b,m.color.a=color;m.scale.x,m.scale.y,m.scale.z=size
        m.points=[Point(*p) for p in points];return m
    def line(ns,i,color,width,points,z, dash=False):
        xy=np.asarray(points)
        if len(xy)<2:return None
        xyz=[(x,y,z) for x,y in xy]
        if dash:
            seg=[(p,q) for j,(p,q) in enumerate(zip(xyz,xyz[1:])) if j%8<4]
            xyz=[a for pair in seg for a in pair]
        return shape(ns,i,Marker.LINE_LIST if dash else Marker.LINE_STRIP,COLORS[color],(width,0.,0.),points=xyz)
    prev=set()
    def paint(t):
        i=max(0,bisect.bisect_right(ts,t+1e-8)-1)
        s=states[i];stamp=rospy.Time.now()
        hit=story.result.get('first_violation')
        contact=hit if hit and t>=hit['t']-.000011 else None
        if contact and 'state' in contact:
            z=contact['state'];s=dict(s)
            s.update(zip(('x','y','yaw','v','w'),z[:5]))
            s.update({'joint'+str(j+1):z[5+j] for j in range(6)})
        transforms=[tfmsg('world','base_link',(s['x'],s['y'],params.get('/dynamic_rviz_simulator/base_z',.115)),
                     tr.quaternion_about_axis(s['yaw'],[0,0,1]),stamp)]
        for name,kind,p,c,xyz,q,axis in joints:
            if name in s and kind in ('continuous','revolute'):q=tr.quaternion_multiply(q,tr.quaternion_about_axis(s[name],axis))
            transforms.append(tfmsg(p,c,xyz,q,stamp))
        broad.sendTransform(transforms)

        ref=story.at(t)[0];ms=[]
        for j,xy in enumerate(ref['original']):
            ms.append(line('initial_reference',j,'original',.025,xy,.022,True))
        if ref['active_id'] not in (None, 1):
            for j, xy in enumerate(ref['active']):
                ms.append(line('controller_confirmed_reference', j, 'active', .021, xy, .032))
        past=[(r['x'],r['y']) for r in states[:i+1:max(1,(i+1)//400)]]+[(s['x'],s['y'])]
        ms.append(line('measured',0,'past',.031,past,.043))
        gx,gy=story.goal
        ms.append(shape('goal',0,Marker.LINE_LIST,(.55,.16,.26,1.),(.019,0.,0.),points=[(gx-.092,gy,.045),(gx+.092,gy,.045),(gx,gy-.092,.045),(gx,gy+.092,.045)]))
        boxes=obstacles.get(round(ts[i],5),[])
        if contact and 'actor' in contact:
            actual=contact['actor'] or []
            if isinstance(actual,dict):actual=[actual]
            boxes=[dict(id=a['id'],**dict(zip(('x','y','z'),a['center'])),**dict(zip(('size_x','size_y','size_z'),a['size']))) for a in actual]
        for b in boxes:
            col=(.24,.50,.66,.93) if int(b['id'])%2 else (.31,.63,.72,.93)
            ms.append(shape('obstacles',int(b['id']),Marker.CUBE,col,[b[key] for key in ('size_x','size_y','size_z')],[b[key] for key in ('x','y','z')]))
        ms=[m for m in ms if m is not None];seen={(m.ns,m.id) for m in ms}
        for ns,j in prev-seen:
            m=Marker();m.header.frame_id='world';m.ns=ns;m.id=j;m.action=Marker.DELETE;ms.append(m)
        prev.clear();prev.update(seen);pub.publish(MarkerArray(ms))
    t0=max(ts[0],story.goal0)
    end=min(ts[-1],story.end)
    times=list(np.arange(t0,end,.20))+[end]
    if args.preview:
        times=sorted(set(float(np.clip(t,t0,end)) for t in (t0,4.4,6.5,8.3,10.5,13.3,16,21,(t0+end)*.6,end)))
    for _ in range(8):paint(t0);pump(.13)
    names=[]
    args.out.parent.mkdir(exist_ok=True,parents=True)
    for j,t in enumerate(times):
        if args.chunk and not (args.chunk[0] <= j < args.chunk[1]):continue
        paint(t);pump(.055);frame.getManager().queueRender();pump(.045)
        paint(t);frame.getManager().queueRender();pump(.080)
        if j+1==len(times) or args.preview or (args.chunk and j==args.chunk[0]):
            paint(t);frame.getManager().queueRender();pump(.140)
        q=app.primaryScreen().grabWindow(int(win.winId())).toImage().convertToFormat(QImage.Format_RGB888)
        b=q.bits();b.setsize(q.byteCount())
        im=Image.frombytes('RGB',(q.width(),q.height()),bytes(b),'raw','RGB',q.bytesPerLine(),1)
        path=(Path(__file__).parent/'cross_frames' if args.chunk else tmp)/('snap%04d.png'%j);im.save(path,compress_level=1); names.append(path)
    if args.chunk:
        print('Rendered new trial chunk', args.chunk,'of',len(times),flush=True)
        return app,win,frame
    # Construct one global GIF palette from representative real frames.
    samples=np.linspace(0,len(names)-1,min(16,len(names)),dtype=int)
    contact_sheet=Image.new('RGB',(320*4,182*4),'#ecf2f3')
    for j,k in enumerate(samples):
        with Image.open(names[k]) as im:contact_sheet.paste(im.resize((320,182)),(j%4*320,j//4*182))
    pal=contact_sheet.quantize(colors=255)
    if args.preview:
        contact_sheet.save(args.out.with_suffix('.png'))
    else:
        contact_sheet.save(Path(__file__).parent/(args.out.stem+'_review.png'))
    imgs=[];dur=[]
    for j,p in enumerate(names):
        with Image.open(p) as im:imgs.append(im.quantize(palette=pal,dither=Image.NONE))
        if j+1<len(names):
            # Give the head-on passing or crossing its own readable run time.
            speed=2.15 if times[j]<21 else (4.3 if crossing else 3.2)
            dur.append(max(40,10*round(100*(times[j+1]-times[j])/speed)))
        else:dur.append(900)
    if not args.preview:
        dur[0]=350
        staged=args.out.with_suffix('.part.gif')
        imgs[0].save(staged,save_all=True,append_images=imgs[1:],duration=dur,disposal=1,loop=0,optimize=False)
        staged.replace(args.out)
    print('Recorded RViz',str(args.out),len(times),t0,end,W,H,'view',focus,dist,flush=True)
    return app,win,frame
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--trial',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path);parser.add_argument('--slot',type=int,default=0)
    parser.add_argument('--dt',type=float,default=.65);parser.add_argument('--speed',type=float,default=4.)
    parser.add_argument('--chunk',type=int,nargs=2);parser.add_argument('--preview',action='store_true');args=parser.parse_args()
    import secrets
    import socket
    from contextlib import ExitStack
    port=11973+args.slot
    os.nice(18)
    os.environ.update(ROS_MASTER_URI=f'http://127.0.0.1:{port}',ROS_IP='127.0.0.1',ROS_HOSTNAME='127.0.0.1',
                      LIBGL_ALWAYS_SOFTWARE='1',LP_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',QT_X11_NO_MITSHM='1')
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('private report ROS master port is already in use')
    with tempfile.TemporaryDirectory(prefix='remani-rviz-plan-') as td, ExitStack() as cleanup:
        tmp=Path(td);os.environ['ROS_HOME']=str(tmp/'ros');os.environ['ROS_LOG_DIR']=str(tmp/'ros'/'log')
        temp_log=(tmp/'processes.log').open('w');cleanup.callback(temp_log.close)
        def child(cmd):
            p=subprocess.Popen(cmd,stdout=temp_log,stderr=subprocess.STDOUT,start_new_session=True)
            def stop():
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGINT)
                    try:p.wait(timeout=4)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=5)
            cleanup.callback(stop);return p
        display=next(n for n in range(171+args.slot,172+args.slot) if not Path(f'/tmp/.X{n}-lock').exists())
        auth=tmp/'xauth';auth.touch(mode=0o600);os.environ.update(DISPLAY=':'+str(display),XAUTHORITY=str(auth))
        subprocess.run(['xauth','-f',str(auth),'source','-'],input=f'add :{display} . {secrets.token_hex(16)}\n'.encode(),check=True)
        xvfb=shutil.which('Xvfb') or str(Path(__file__).parent/'extracted/usr/bin/Xvfb')
        x=child([xvfb,f':{display}','-screen','0','1100x740x24','-dpi','96','-nolisten','tcp','-auth',str(auth),'+extension','GLX','+render','-noreset'])
        core=child(['roscore','-p',str(port)])
        for _ in range(150):
            if x.poll() is not None or core.poll() is not None:raise RuntimeError((tmp/'processes.log').read_text()[-1800:])
            try:
                v=ServerProxy(os.environ['ROS_MASTER_URI']).getPid('/startup')
                if v[0]==1 and subprocess.run(['xdpyinfo'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:break
            except OSError:pass
            time.sleep(.07)
        else:raise RuntimeError('private RViz X11/ROS startup timed out')
        keep=visual(args,tmp)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)


if __name__=='__main__':main()

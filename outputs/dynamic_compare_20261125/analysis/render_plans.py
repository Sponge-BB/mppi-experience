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

from planning_story import ROOT,SCENE_NAMES,Story

W,H=900,490
COLORS={'original':(.30,.43,.64,.87),'active':(.0,.33,.77,.98),'pending':(.97,.48,.03,1.),'old':(.45,.52,.60,.54),
        'past':(.03,.56,.36,1.),'global':(.2,.47,.65,.75),'search':(.93,.45,.08,.80),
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
    assets=Path('/tmp/remani_report_xserver_25/display_assets/src')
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
        if d['Class']=='rviz/Grid':d['Alpha']=.32
        else:d['Alpha']=1.
    ds.append(dict(Class='rviz/MarkerArray',Name='Recorded REMANI planning',Enabled=True,**{'Marker Topic':'/report/planning_geometry','Queue Size':2}))
    mgr['Displays']=ds;mgr['Global Options'].update({'Frame Rate':24,'Background Color':'237; 241; 245'})
    arm=story.scene=='arm_head_on'
    mgr['Views']['Current'].update({'Distance':5.45 if arm else 6.9,'Pitch':.54 if arm else 1.11,
        'Yaw':-1.62,'Focal Point':{'X':1.65,'Y':0.,'Z':.55 if arm else .23},'Target Frame':'world'})
    vm['Panels']=[];vm['Window Geometry']={'Width':W,'Height':H}
    config=tmp/'render.rviz';config.write_text(yaml.safe_dump(vm))
    app=QApplication([]);win=QWidget();win.setWindowFlags(Qt.FramelessWindowHint)
    layout=QVBoxLayout(win);layout.setContentsMargins(0,0,0,0);layout.setSpacing(0)
    heading=QLabel();heading.setFixedHeight(38);heading.setStyleSheet('background:#253e51;color:white;font: bold 17px "Noto Sans CJK SC";padding-left:15px')
    frame=rviz.VisualizationFrame();frame.setSplashPath('');frame.initialize();frame.loadDisplayConfig(str(config))
    frame.menuBar().hide();frame.statusBar().hide();frame.setHideButtonVisibility(False)
    for w in frame.findChildren(QDockWidget)+frame.findChildren(QToolBar):w.hide()
    frame.setMinimumSize(W,H);frame.setMaximumSize(W,H)
    tail=QLabel();tail.setFixedHeight(72);tail.setStyleSheet('background:#f8fafb;color:#273c43;font:14px "Noto Sans CJK SC";padding-left:13px')
    for w in (heading,frame,tail):layout.addWidget(w)
    win.resize(W,H+110);win.move(0,0);win.show()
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
        ref,raw,stage,control,phase=story.at(t);ms=[];counts=Counter()
        for array in ref['old']:
            for p in array:ms.append(line('历史参考',len(ms),'old',.035,p,.028,True))
        for j,p in enumerate(ref['original']):ms.append(line('首条参考',j,'original',.065,p,.040,True))
        for j,p in enumerate(ref['active']):ms.append(line('执行参考',j,'active',.040,p,.066))
        for j,p in enumerate(ref['pending']):ms.append(line('发布待接',j,'pending',.046,p,.062,True))
        # Older messages stay in their namespace and are replaced/deleted according to the
        # recorded ADD/DELETE operations. The scale and style are adapted for legibility.
        for topic,src in raw:
            if src.header.frame_id.strip('/') not in ('world','map','odom'):continue
            if not src.points:continue
            m=copy.deepcopy(src);m.ns='raw/'+topic+'/'+m.ns;m.header.frame_id='world';m.header.stamp=rospy.Time(0)
            m.lifetime=rospy.Duration(0);m.pose.position.z+=.019 if topic=='global_traj' else .045
            col='global' if topic=='global_traj' else ('opt' if topic.startswith(('optimal','optmizing')) else 'search')
            m.color.r,m.color.g,m.color.b,m.color.a=COLORS[col];m.colors=[]
            if m.type in (Marker.LINE_STRIP,Marker.LINE_LIST):m.scale.x=.020 if col=='global' else .027
            elif m.type in (Marker.SPHERE_LIST,Marker.CUBE_LIST,Marker.POINTS):
                sz=.028 if topic=='global_traj' or topic.endswith('search_nodes') else .054
                m.scale.x=m.scale.y=m.scale.z=sz
            ms.append(m);counts[topic]+=1
        stride=max(1,(i+1)//320)
        past=[(r['x'],r['y']) for r in states[:i+1:stride]]+[(s['x'],s['y'])]
        ms.append(line('实走',0,'past',.048,past,.087))
        if t>=story.goal0:
            gx,gy=story.goal
            ms.append(shape('目标',0,Marker.LINE_LIST,(.79,.13,.22,1),(.032,0.,0.),points=[(gx-.13,gy,.073),(gx+.13,gy,.073),(gx,gy-.13,.073),(gx,gy+.13,.073)]))
        boxes=obstacles.get(round(ts[i],5),[])
        if contact and 'actor' in contact:
            actual=contact['actor'] or []
            if isinstance(actual,dict):actual=[actual]
            boxes=[dict(id=a['id'],**dict(zip(('x','y','z'),a['center'])),
                        **dict(zip(('size_x','size_y','size_z'),a['size']))) for a in actual]
        for box in boxes:
            n=int(box['id']);pos=[box[k] for k in ('x','y','z')];size=[box[k] for k in ('size_x','size_y','size_z')]
            ms.append(shape('障碍',n,Marker.CUBE,(.87,.23,.13,.78),size,pos))
        ms=[m for m in ms if m is not None];keys={(m.ns,m.id) for m in ms}
        for ns,j in prev-keys:
            m=Marker();m.header.frame_id='world';m.ns=ns;m.id=j;m.action=Marker.DELETE;ms.append(m)
        prev.clear();prev.update(keys);pub.publish(MarkerArray(ms))
        sim_time=t-story.goal0
        phase_title={'goal_reached':'已到达','collision_hold':'碰撞后停止','obstacle_active':'障碍在场'}.get(phase,'场内无活动障碍')
        if contact:phase_title='发生碰撞 · 停止' if contact['reason']=='collision' else '触发约束 · 停止'
        elif t>=story.end-.000011:phase_title='已到达' if story.result['goal_reached'] else '记录截止 · 未到达'
        heading.setText(f"{SCENE_NAMES.get(story.scene,story.scene)}　|　{args.label}　　目标发出后 {max(0.,sim_time):.2f} 秒　　{phase_title}")
        leg='<span style="color:#385b85">┄ 初始 / 历史</span> │ <span style="color:#b77409">┄ 新发待接</span> │ <span style="color:#0753b3">━ 确认执行</span> │ <span style="color:#008658">━ 实走</span> │ <span style="color:#c46c16">● 搜索 / 初值</span> │ <span style="color:#913c90">● 优化点</span> │ <span style="color:#b82038">＋ 目标</span>'
        evidence='有原始中间规划消息' if story.nonempty else '本轮仅记录发布路线；中间候选无记录'
        tail.setText(f"{leg}<br>规划 / 接管 · {stage}　│　确认路线 {ref['active_id'] or '无'}　│　{control}<br>{evidence}　│　底盘实测线速 {s['v']:+.2f} 米/秒")
        return {'after_goal_s':round(sim_time,3),'active':ref['active_id'],'pending':ref['pending_id'],
                'published':ref['published_id'],'terminal_phase':phase_title,'planner':stage,'control':control,
                'observed_raw_marker_layers':dict(counts),'obstacle_ids':[int(b['id']) for b in boxes]}
    start=max(ts[0],story.goal0-.05)
    times=list(np.arange(start,story.end,args.dt))+[story.end]
    # Brief real planner packets can appear between normal playback frames; preserve
    # their recorded ordering, including the first usable path and handovers.
    changes=[t+.00001 for t,_ in story.refs]
    last_seen={}
    path_topics={'kinoastar/path','init_waypoints','optimal_waypoints','optmizing_traj','failed_list'}
    for t,topic,m in story.markers:
        if m.action==0 and m.points and (topic in path_topics or topic not in last_seen or t-last_seen[topic]>.40):
            changes.append(t+.00001);last_seen[topic]=t
    times=sorted(set(round(x,5) for x in times+changes if start<=x<=story.end))
    if args.preview:
        times=sorted(set([start]+[min(story.end,t+.025) for t,_ in story.refs]+
                         [min(story.end,t+.025) for t,_ in story.logs[::max(1,len(story.logs)//3)]]+[story.end]))
    for _ in range(5):paint(start);pump(.13)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    metas=[];pictures=[];pick=None
    for j,t in enumerate(times):
        info=paint(t);pump(.070);frame.getManager().queueRender();pump(.065)
        # Re-send identical TF to let RobotModel's frame listener/sample queue settle.
        paint(t);frame.getManager().queueRender();pump(.065)
        q=app.primaryScreen().grabWindow(int(win.winId())).toImage().convertToFormat(QImage.Format_RGB888)
        ptr=q.bits();ptr.setsize(q.byteCount())
        im=Image.frombytes('RGB',(q.width(),q.height()),bytes(ptr),'raw','RGB',q.bytesPerLine(),1)
        name=tmp/(f'f{j:04d}.png');im.save(name,compress_level=1); pictures.append(name);metas.append(info)
        if pick is None and (info['active'] or 0)>=2:pick=j
    size=Image.open(pictures[0]).size
    sheet=Image.new('RGB',(200*4,135*3))
    for j,idx in enumerate(np.linspace(0,len(pictures)-1,12,dtype=int)):
        with Image.open(pictures[idx]) as im:sheet.paste(im.resize((200,135)),(j%4*200,j//4*135))
    pal=sheet.quantize(colors=255)
    frames=[];durations=[]
    raw_durations=[max(40,10*round(100*(b-a)/args.speed)) for a,b in zip(times,times[1:])]+[1250]
    seen_layers=set();last_route=(None,None)
    for info,f,duration in zip(metas,pictures,raw_durations):
        layers=set(info['observed_raw_marker_layers'])
        route=(info['active'],info['published'])
        if layers-seen_layers or route!=last_route:duration=max(580,duration)
        seen_layers.update(layers);last_route=route
        info['display_duration_ms']=duration
        with Image.open(f) as im:encoded=im.convert('RGB').quantize(palette=pal,dither=Image.NONE)
        if frames and not ImageChops.difference(frames[-1].convert('RGB'),encoded.convert('RGB')).getbbox():
            durations[-1]+=duration
        else:
            frames.append(encoded);durations.append(duration)
        info['gif_frame']=len(frames)-1
    dest=args.out.with_suffix('.gif');temp=tmp/'output.gif'
    frames[0].save(temp,save_all=True,append_images=frames[1:],duration=durations,disposal=1,loop=0,optimize=False)
    staged=dest.with_suffix('.part.gif');shutil.copyfile(temp,staged);staged.replace(dest)
    starts=[t for t,topic,m in story.markers if topic in ('kinoastar/path','kinoastar/search_nodes','init_waypoints')
            and m.action==0 and m.points and start<=t<=story.end]
    first_obstacle=min(obstacles,default=float('inf'))
    search_time=next((t for t in starts if t>=first_obstacle),starts[0] if starts else None)
    keyshots={'initial':next((i for i,row in enumerate(metas) if row['active']),0),'terminal':len(metas)-1}
    if search_time is not None:keyshots['search']=min(len(metas)-1,bisect.bisect_left(times,search_time))
    if pick is not None:keyshots['replacement']=pick
    for name,idx in keyshots.items():
        shutil.copyfile(pictures[idx],dest.with_name(dest.stem+'_'+name+'.png'))
    descriptor={'renderer':'ROS Noetic RViz/OGRE on private Xvfb, current meshes and recorded robot description; status labels from recorded logs and messages',
        'trial':str(args.trial.resolve()),'bag':str(story.bag) if story.bag else None,'active_source':story.active_source,
        'polynomial_source':story.publication_source,
        'fast_action_source':'mppi_full.selection on command_delivered for crossing_yield, crossing_arc, overhead_arm_retraction; otherwise reported mode or state',
        'counts_original_bag_markers':dict(story.counts),'nonempty_original_bag_markers':dict(story.nonempty),
        'raw_marker_topics_displayed':sorted({k for row in metas for k in row['observed_raw_marker_layers']}),
        'size_px':size,'frames':metas,'encoded_frames':len(frames),'production_speed':args.speed,'preview':args.preview,
        'keyframes_after_goal_s':{name:metas[idx]['after_goal_s'] for name,idx in keyshots.items()},
        'timeline_focus':'New planner layers, publication, and controller acceptance are held for >=580 ms; displayed timestamps always refer to recorded time.'}
    staged_meta=dest.with_suffix('.part.json')
    staged_meta.write_text(json.dumps(descriptor,ensure_ascii=False,indent=2)+'\n')
    staged_meta.replace(dest.with_suffix('.json'))
    print('RViz recorded',dest,len(frames),size,flush=True)
    return app,win,frame


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--trial',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path);parser.add_argument('--label',required=True)
    parser.add_argument('--dt',type=float,default=.65);parser.add_argument('--speed',type=float,default=4.)
    parser.add_argument('--preview',action='store_true');args=parser.parse_args()
    if not args.preview:
        manifest=args.trial/'planning_bag_metadata.json'
        if not manifest.is_file() or not json.loads(manifest.read_text()).get('presentation_ready'):
            raise ValueError('Formal RViz output requires a verified, finalized planning bag including all planning stages')
    import secrets
    import socket
    from contextlib import ExitStack
    port=11949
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
        display=next(n for n in range(151,161) if not Path(f'/tmp/.X{n}-lock').exists())
        auth=tmp/'xauth';auth.touch(mode=0o600);os.environ.update(DISPLAY=':'+str(display),XAUTHORITY=str(auth))
        subprocess.run(['xauth','-f',str(auth),'source','-'],input=f'add :{display} . {secrets.token_hex(16)}\n'.encode(),check=True)
        xvfb=shutil.which('Xvfb') or '/tmp/remani_report_xserver_25/extracted/usr/bin/Xvfb'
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

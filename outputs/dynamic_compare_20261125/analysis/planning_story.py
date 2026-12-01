"""Time-indexed REMANI evidence for the RViz film; only packets already emitted by time t are shown."""
import bisect
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src/mm_remani/scripts'))
from mppi.native_reference import reference_polynomial

SCENE_NAMES={'single_transverse_crossing':'行人横穿','straight_oncoming_pass':'行人迎面',
             'arm_head_on':'高处障碍迎面移动','sequence':'先迎面，再横穿','arm_box':'高处静止障碍'}
MARKER_TOPICS=('global_traj','a_star_list','init_ctrl_pts','init_debug_list','init_waypoints','optimal_waypoints','optimal_ctrl_pts',
               'optmizing_traj','kinoastar/path','kinoastar/search_nodes','kinoastar/local_start_goal','failed_list')
MODE_NAMES={'nominal':'跟随参考','whole_body_fallback':'移动底盘与机械臂避障','arm_only':'沿底盘参考调整机械臂',
            'standby_hold':'保持待机位','reference_wait_hold':'等待路线','obstacle_retry_brake':'制动等待',
            'standby_extension':'向待机位伸展','native_startup_handoff':'接入初始参考',
            'reference_changed_during_plan':'计算期间收到更新','collision_snapshot_unavailable':'等待地图快照',
            'native_reference_cancelled':'慢层路线已撤销','no_feasible_candidate':'本轮没有可行避让动作',
            'braking_for_new_obstacle_scan':'收到新障碍扫描，正在制动','obstacle_forecast_too_short_for_braking':'预测时长不足以确认制动',
            'waiting_collision_snapshot':'等待地图','crossing_yield':'选中横穿让行动作','crossing_arc':'选中横穿绕行弧线',
            'overhead_arm_retraction':'选中高位避障收臂动作'}
NATIVE_NAMES={'waiting_for_driver':'等待驱动','waiting_for_arm_command_ack':'等待机械臂确认',
              'waiting_for_native_reference':'等待慢层路线','waiting_for_obstacle_observation':'等待障碍观测',
              'following_native_reference':'跟踪慢层路线','planner_stop':'收到规划器停车指令'}


def last(rows,t,fallback):
    i=bisect.bisect_right([r[0] for r in rows],t)-1
    return rows[i][1] if i>=0 else fallback


def curve(raw):
    if hasattr(raw,'trajectory'): return reference_polynomial(raw,step=.075)[:,1:3]
    return reference_polynomial(SimpleNamespace(singul=raw['singul'],
        trajectory=[SimpleNamespace(**p) for p in raw['trajectory']]),step=.075)[:,1:3]


class Story:
    def __init__(self,trial):
        self.trial=trial
        result=json.loads((trial/'result.json').read_text())
        self.result=result
        origin=1000.+result['start_time_s']
        self.scene=result['scene']; self.end=result['elapsed_s'];self.goal0=None
        self.goal=[3.,0.]
        self.refs=[];self.poll=[];self.status=[];self.stages=[]
        self.logs=[];self.markers=[];self.counts=Counter();self.nonempty=Counter(); self.drawn=Counter()
        source=[];progress=[]
        for e in map(json.loads,(trial/'control_events.jsonl').open()):
            d=e['data'];k=e['kind'];t=e['ros_time']-origin
            if k=='native_trajectory':
                m=yaml.safe_load(d) if isinstance(d,str) else d
                stamp=m['header']['stamp'];ns=int(stamp['secs'])*10**9+stamp['nsecs']
                source.append((t,m['action'],m['trajectory_id'],ns,m))
            elif k=='controller_progress':progress.append((t,int(round(d[0]*1.e9))))
            elif k=='auto_goal': self.goal0=t
            elif k=='scene':
                self.stages.append((d['sim_time_s']-result['start_time_s'],d['phase']))
                if d.get('goal'): self.goal=d['goal'][:2]
                if d.get('goal_reached'): self.end=min(self.end,d['sim_time_s']-result['start_time_s'])
            elif k=='mppi_full':
                s=d.get('mode') if d.get('state')=='command_delivered' else d.get('state')
                if d.get('state')=='command_delivered' and d.get('selection') in ('crossing_yield','crossing_arc','overhead_arm_retraction'):s=d['selection']
                if s:self.status.append((t,'MPPI · '+MODE_NAMES.get(s,s)))
            elif k=='native_execution_status':
                try:n=json.loads(d) if isinstance(d,str) else d
                except ValueError:n=d
                state=n.get('state',n.get('reason','')) if isinstance(n,dict) else str(n)
                if state:self.status.append((t,'原生控制 · '+NATIVE_NAMES.get(state,state)))
        if self.goal0 is None:raise ValueError('missing goal for '+str(trial))
        if result.get('first_violation'): self.end=min(self.end,result['first_violation']['t'])
        self.bag=next((p for p in (trial/'planning.bag',trial/'geometry.bag') if p.is_file()),None)
        if self.bag:
            import rosbag
            bag_source=[]
            names={'/remani_planner_node/'+key:key for key in MARKER_TOPICS}
            with rosbag.Bag(str(self.bag)) as bag:
                for topic,msg,receipt in bag.read_messages(topics=list(names)+['/planning/trajectory']):
                    t=receipt.to_sec()-origin
                    if topic=='/planning/trajectory':
                        bag_source.append((t,msg.action,msg.trajectory_id,msg.header.stamp.to_nsec(),msg))
                        continue
                    short=names[topic]
                    for m in (msg.markers if hasattr(msg,'markers') else [msg]):
                        self.counts[short]+=1
                        if m.action==0 and len(m.points):self.nonempty[short]+=1
                        self.markers.append((t,short,m))
            if bag_source: source=bag_source
        self.active_source='controller_progress.vector.x matched to published polynomial stamp within one ns'
        self.publication_source='/planning/trajectory' if self.bag and bag_source else 'native_trajectory'
        stream=[(r[0],'route',r[1:]) for r in source]+[(t,'progress',ns) for t,ns in progress]
        curves={};ids={};eligible=set();first=submitted=active=last_report=None;history=[]
        for t,which,data in sorted(stream,key=lambda r:r[0]):
            if which=='route':
                kind,ident,ns,packet=data
                if kind in (3,4):continue
                if kind in (2,5):
                    if submitted is not None and submitted not in history:history.append(submitted)
                    active=submitted=last_report=None;eligible.clear();event='规划器撤销路线'
                elif kind==1:
                    if ident==1:
                        if submitted is not None and submitted!=ns and submitted not in history:history.append(submitted)
                        submitted=ns;curves[ns]=[];eligible.add(ns)
                        if ns not in ids:ids[ns]=len(ids)+1
                        if first is None:first=ns
                    elif ns!=submitted:continue
                    curves[ns]=curves[ns]+[curve(packet)]
                    if last_report is not None and abs(last_report-ns)<=1:active=ns
                    event=('发布路线 '+str(ids[ns])) if ident==1 else ('补全路线 '+str(ids[ns]))
                else:continue
            else:
                last_report=data
                current=next((k for k in reversed(curves) if k in eligible and abs(k-data)<=1),None)
                if data and current is None:continue
                if active==current:continue
                active=current;event='控制器确认执行路线 '+str(ids[active]) if active is not None else '控制器报告当前无执行路线'
            old=[curves[key] for key in history[-3:] if key not in (first,active,submitted)]
            pending=submitted if submitted!=active else None
            self.refs.append((t,dict(original=curves.get(first,[]),active=curves.get(active,[]),old=old,
                        pending=curves.get(pending,[]),pending_id=ids.get(pending),published_id=ids.get(submitted),
                        active_id=ids.get(active),event=event)))
        logfiles=list((trial/'roslog'/'latest').glob('remani_planner_node-*-stdout.log'))
        if not logfiles:logfiles=list((trial/'roslog').glob('*/remani_planner_node-*-stdout.log'))
        if logfiles:
            self.log_source=str(logfiles[0].relative_to(trial))
            for line in logfiles[0].open(errors='replace'):
                m=re.search(r'\[[0-9.]+,\s*(\d+\.\d+)\]',line)
                if not m:continue
                t=float(m[1])-origin; msg=None
                if 'Try to replan a safe trajectory' in line:msg='开始重新规划'
                elif 'Run short-horizon A* dynamic repair' in line:msg='正在用 A* 搜索新的绕行路线'
                elif 'repair=failed' in line:msg='本次搜索没有可用解'
                elif 'repair=success' in line or 'optimization result is : Success' in line:msg='规划器求得候选解'
                elif 'Manual target keeps' in line:msg='收到目标，规划初始路线'
                if msg:self.logs.append((t,msg))
        self.status.sort();self.logs.sort();self.refs.sort(key=lambda r:r[0])
        self.active_raw={};self.marker_idx=0;self.last_t=-1.e9

    def at(self,t):
        if t<self.last_t:self.active_raw={};self.marker_idx=0
        self.last_t=t
        while self.marker_idx<len(self.markers) and self.markers[self.marker_idx][0]<=t:
            when,topic,msg=self.markers[self.marker_idx];self.marker_idx+=1
            key=(topic,msg.ns,msg.id)
            if msg.action==3:self.active_raw={k:v for k,v in self.active_raw.items() if k[0]!=topic}
            elif msg.action==2 or (msg.type in (4,5,6,7,8) and not msg.points):self.active_raw.pop(key,None)
            elif msg.action==0:self.active_raw[key]=(when,msg)
        active=[(key[0],m) for key,(when,m) in self.active_raw.items()
                if not m.lifetime.to_sec() or t<when+m.lifetime.to_sec()]
        ref=last(self.refs,t,dict(original=[],active=[],old=[],pending=[],pending_id=None,published_id=None,
                                  active_id=None,event='等待首条路线'))
        ref_log=[(a,b['event']) for a,b in self.refs]
        recent=last(sorted(self.logs+ref_log,key=lambda a:a[0]),t,'等待目标')
        return ref,active,recent,last(self.status,t,'等待控制状态'),last(self.stages,t,'等待启动')

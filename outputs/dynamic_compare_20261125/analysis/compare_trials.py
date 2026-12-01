#!/usr/bin/env python3
"""Plot matched simulated trials. Example: --name crossing '原生=/path/to/run' ..."""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
import yaml
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'src/mm_remani/scripts'))
from dynamic_rviz_scene import box_gaps
from mppi.active_arm_model import PiperArmModel
from mppi.native_reference import reference_polynomial

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Noto Sans CJK JP', 'DejaVu Sans'],
                     'axes.unicode_minus': False, 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})
BLUE, ORANGE, GREEN, GRAY, PURPLE = '#195c8d', '#c35c17', '#227f66', '#777a83', '#94558a'


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def values(record, names):
    return [float(record[k]) for k in names]


def intervals(time, condition):
    changes = np.diff(np.r_[False, condition, False].astype(int))
    return [(float(time[a]), float(time[b-1])) for a, b in zip(np.flatnonzero(changes == 1),
                                                               np.flatnonzero(changes == -1))]


def finite_min(arr):
    vals = arr[np.isfinite(arr)]
    return float(vals.min()) if len(vals) else None


def analyze(label, path):
    result = json.loads((path/'result.json').read_text())
    audit = []
    with (path/'control_events.jsonl').open() as stream:
        wanted = {'auto_goal', 'scene', 'native_trajectory', 'planner_finish', 'execution_reference'}
        events = []
        for line in stream:
            e = json.loads(line)
            kind, d = e['kind'], e['data']
            if kind in wanted: events.append(e)
            elif kind=='mppi_full':
                info = d.get('candidate_diagnostics') or {}
                audit.append((e['ros_time'],kind,(d.get('state'),d.get('mode'),d.get('cycle_ms'),
                                                  d.get('selection') or info.get('selection'),d.get('base_v'))))
            elif kind in ('issued_base','issued_arm') and isinstance(d,list) and isinstance(d[-1],str):
                audit.append((e['ros_time'],kind,d[-1]))
    states = rows(path/'state.csv')
    data = {k: np.asarray([float(r[k]) for r in states]) for k in states[0]}
    rawt = data['t']
    scene = [e['data'] for e in events if e['kind'] == 'scene']
    start = result['start_time_s']
    # The simulator publishes ROS /clock as 1000 + its integration clock.
    origin = 1000.
    if not any(abs(e['ros_time']-origin-e['data']['sim_time_s']) < .1 for e in events if e['kind']=='scene'):
        raise ValueError('unknown simulator clock offset in '+str(path))
    goal_stamp = next(e['ros_time'] for e in events if e['kind']=='auto_goal')
    zero = goal_stamp-origin-start
    time = rawt-zero
    goal = np.asarray(next(s['goal'] for s in scene if s.get('goal')), dtype=float)
    arrival = next((s['sim_time_s']+origin-goal_stamp for s in scene if s.get('goal_reached')), None)
    planner_finish = next((e['ros_time']-goal_stamp for e in events
                           if e['kind']=='planner_finish' and e['data'] is True), None)
    violation = result.get('first_violation')
    hit = violation['t']-zero if violation else None
    run_end = result['elapsed_s']-zero
    cuts = [(run_end,'记录结束')]
    if arrival is not None: cuts.append((arrival,'到达'))
    if hit is not None: cuts.append((hit,'碰撞' if violation['reason']=='collision' else '约束失败'))
    end, outcome = min(cuts, key=lambda p:p[0])
    if outcome=='记录结束' and not result['goal_reached']: outcome='截止未到达'
    if outcome=='记录结束' and result['goal_reached']:
        raise ValueError('missing first observed goal confirmation: '+str(path))
    clip = (time >= -1.e-8) & (time <= end+1.e-8)
    pose = np.column_stack([data[k] for k in ('x','y','yaw')])
    q = np.column_stack([data['joint'+str(i)] for i in range(1,7)])
    model = PiperArmModel.from_parameters(path/'parameters.yaml')
    spheres = model.body_spheres_batch(q, pose)
    n_fixed = len(model.fixed_spheres)
    gaps = np.full((len(time),2),np.nan)
    tracks = defaultdict(list)
    actor_gaps = defaultdict(list)
    first_velocity = {}
    for row in rows(path/'obstacles.csv'):
        rt = float(row['t'])
        idx = int(np.searchsorted(rawt, rt))
        if idx==len(time) or abs(rawt[idx]-rt)>1.e-6: raise ValueError('unsynced obstacle record')
        center = values(row,['x','y','z'])
        size = values(row,['size_x','size_y','size_z'])
        dist = box_gaps(spheres[idx], dict(center=center,size=size))
        gaps[idx] = np.fmin(gaps[idx],[dist[:n_fixed].min(),dist[n_fixed:].min()])
        if clip[idx]:
            tracks[row['id']].append((time[idx],*center,*size))
            actor_gaps[row['id']].append((dist[:n_fixed].min(),dist[n_fixed:].min()))
            first_velocity.setdefault(row['id'],values(row,['vx','vy','vz']))
    tracks = {k: np.array(v) for k,v in tracks.items()}
    present = np.isfinite(gaps[:,0]) & clip
    present_ranges = intervals(time,present)
    sensed_at = None
    if (path/'sensor_visibility.csv').exists():
        visible = [float(r['stamp_ros_s'])-goal_stamp for r in rows(path/'sensor_visibility.csv')
                   if int(r['actor_visible_points'])>0]
        sensed_at = next((t for t in visible if 0 <= t <= end),None)
    route = pose[clip,:2]
    base_start = route[0]
    forward = goal[:2]-base_start
    straight = float(np.linalg.norm(forward))
    normal = np.array([-forward[1],forward[0]])/straight if straight>1.e-6 else None
    lateral = (pose[:,:2]-base_start)@normal if normal is not None else np.full(len(pose),np.nan)
    yaw = np.rad2deg(np.unwrap(pose[:,2])-pose[np.flatnonzero(clip)[0],2])
    elapsed_appearance = result.get('appearance_time_s')
    appeared = elapsed_appearance+origin-goal_stamp if elapsed_appearance is not None else None
    after = clip & (time >= appeared if appeared is not None else False)
    stopped = (np.abs(data['v'])<.025) & (np.abs(data['w'])<.05)
    still = intervals(time,after & stopped)
    during = intervals(time,present & stopped)
    anchor = max(0,int(np.searchsorted(time,appeared,side='right'))-1) if appeared is not None else 0
    arm_change = np.max(np.abs(np.rad2deg(q-q[anchor])),axis=1)
    refs = []
    for e in events:
        t = e['ros_time']-goal_stamp
        if e['kind']!='native_trajectory' or t>end: continue
        raw = yaml.safe_load(e['data']) if isinstance(e['data'],str) else e['data']
        if raw['action']!=1 or not raw.get('trajectory'): continue
        msg = SimpleNamespace(singul=raw['singul'],trajectory=[SimpleNamespace(**piece) for piece in raw['trajectory']])
        stamp = raw['header']['stamp']
        key = (stamp['secs'],stamp['nsecs'])
        points = reference_polynomial(msg,step=.04)[:,1:3]
        refs.append((t,key,points))
    reported = {}
    for e in events:
        if e['kind']=='execution_reference' and e['data']['action']==1 and e['ros_time']-goal_stamp<=end:
            reported.setdefault(e['data']['stamp_ns'],e['ros_time']-goal_stamp)
    entries = []
    for t,key,points in refs:
        if entries and entries[-1]['key']==key:
            entries[-1]['parts'].append(points)
        else: entries.append(dict(key=key,at=t,parts=[points]))
    reference_metrics = []
    for i,entry in enumerate(entries):
        parts = entry['parts']
        p = np.vstack(parts)
        sides = (p-base_start)@normal if normal is not None else None
        until = entries[i+1]['at'] if i+1<len(entries) else end+1.e-8
        watch = clip & (time>=entry['at']) & (time<until)
        deviations = cKDTree(p).query(pose[watch,:2],k=1)[0] if watch.any() else []
        reference_metrics.append(dict(after_goal_s=entry['at'],pieces=len(parts),
            length_m=float(sum(np.linalg.norm(np.diff(part,axis=0),axis=1).sum() for part in parts)),
            lateral_min_m=float(sides.min()) if sides is not None else None,
            lateral_max_m=float(sides.max()) if sides is not None else None,
            median_measured_distance_to_sampled_reference_m=float(np.median(deviations)) if len(deviations) else None,
            p95_measured_distance_to_sampled_reference_m=float(np.percentile(deviations,95)) if len(deviations) else None))
    path_length = float(np.linalg.norm(np.diff(route,axis=0),axis=1).sum())
    contact_gaps = violation.get('box_gaps_m') if violation and hit is not None and abs(end-hit)<1.e-6 else None
    gap_min = [finite_min(gaps[clip,col]) for col in (0,1)]
    ext_min = finite_min(data['external_gap_m'][clip])
    if contact_gaps:
        for col,name in enumerate(('base','arm')):
            candidates = [v[name] for v in contact_gaps.values()]
            gap_min[col] = min(candidates+([gap_min[col]] if gap_min[col] is not None else []))
    if violation and hit is not None and abs(end-hit)<1.e-6:
        ext_min = min(ext_min,violation['external_gap_m'])
    closest = np.fmin(gaps[:,0],gaps[:,1])
    joint_gaps = [g for g in gap_min if g is not None]
    close_idx = np.where(present,closest,np.inf).argmin() if present.any() else None
    closest_t = float(time[close_idx]) if close_idx is not None else None
    if contact_gaps and (close_idx is None or min(joint_gaps)<closest[close_idx]): closest_t=hit
    reverse = float(np.trapz(np.maximum(-data['v'][clip],0.),time[clip]))
    clearance_time = clear_path = clear_start_distance = clear_excess = None
    complete_set = 'sequence' not in result['scene'] or '3' in tracks
    if present.any() and complete_set:
        next_idx = np.flatnonzero(present)[-1]+1
        if next_idx < len(time) and clip[next_idx]:
            clearance_time = float(time[next_idx])
            tail = pose[clip & (time>=clearance_time),:2]
            clear_path = float(np.linalg.norm(np.diff(tail,axis=0),axis=1).sum())
            clear_start_distance = float(np.linalg.norm(tail[0]-goal[:2]))
            clear_excess = clear_path - (clear_start_distance-float(np.linalg.norm(tail[-1]-goal[:2])))
    per_actor = {}
    for ident,track in tracks.items():
        gap = np.asarray(actor_gaps[ident]).min(axis=0)
        if contact_gaps and ident in contact_gaps:
            gap = np.minimum(gap,[contact_gaps[ident]['base'],contact_gaps[ident]['arm']])
        per_actor[ident] = dict(first_after_goal_s=float(track[0,0]),last_after_goal_s=float(track[-1,0]),
            first_center_m=track[0,1:4].tolist(),last_center_m=track[-1,1:4].tolist(),
            size_m=track[0,4:7].tolist(),initial_velocity_mps=first_velocity[ident],
            observed_horizontal_path_m=float(np.linalg.norm(np.diff(track[:,1:3],axis=0),axis=1).sum()),
            min_base_gap_m=float(gap[0]),min_arm_gap_m=float(gap[1]))
    controller_sources = {kind:dict(Counter(val for t,k,val in audit if k==kind and 0<=t-goal_stamp<=end))
                          for kind in ('issued_base','issued_arm')}
    encounter_modes, encounter_states, cycles = Counter(),Counter(),[]
    through_cutoff_states, delivered_crossing_selections,delivered_selections = Counter(),Counter(),Counter()
    selected_context={}
    for t,k,val in audit:
        if k!='mppi_full' or not 0<=t-goal_stamp<=end:continue
        state,mode,cycle,selection,base_v = val
        through_cutoff_states[state or 'unspecified']+=1
        if state=='command_delivered' and selection in ('crossing_yield','crossing_arc'):
            delivered_crossing_selections[selection]+=1
        if state=='command_delivered' and isinstance(selection,str):delivered_selections[selection]+=1
        seen=any(a<=t-goal_stamp<=b for a,b in present_ranges)
        if state=='command_delivered' and selection in ('overhead_arm_retraction','crossing_yield','crossing_arc'):
            elapsed=t-goal_stamp
            rec=selected_context.setdefault(selection,dict(first_after_goal_s=elapsed,last_after_goal_s=elapsed,
                while_actor_present=0,after_final_actor_departure=0,other_samples=0,selected_forward_speed_range_mps=None))
            rec['last_after_goal_s']=elapsed
            rec['while_actor_present' if seen else 'after_final_actor_departure' if clearance_time is not None and elapsed>=clearance_time else 'other_samples']+=1
            if base_v is not None:
                bounds=rec['selected_forward_speed_range_mps'] or [base_v,base_v]
                rec['selected_forward_speed_range_mps']=[min(bounds[0],base_v),max(bounds[1],base_v)]
        if not seen:continue
        encounter_states[state or 'unspecified']+=1
        if state=='command_delivered':
            encounter_modes[mode or 'unspecified']+=1
        if cycle is not None and np.isfinite(cycle): cycles.append(cycle)
    metrics = dict(label=label, run_directory=str(path),scene=result['scene'],group=result['group'],
        recorded_result_reason=result['reason'],outcome=outcome,goal_pose=goal.tolist(),
        first_scene_goal_confirmed_after_goal_s=arrival,first_planner_finish_after_goal_s=planner_finish,
        window_end_after_goal_s=end,first_violation_after_goal_s=hit,first_violation_reason=violation['reason'] if violation else None,
        first_violation_actor_gaps_m=contact_gaps,
        goal_error_at_window_end_m=float(np.linalg.norm(route[-1]-goal[:2])),
        before_goal_or_cutoff_path_m=path_length,initial_goal_distance_m=straight,
        reverse_distance_m=reverse,last_actor_gone_after_goal_s=clearance_time,
        path_after_last_actor_gone_m=clear_path,goal_distance_when_last_actor_gone_m=clear_start_distance,
        extra_path_after_last_actor_gone_m=clear_excess,actors=per_actor,
        extra_path_over_initial_distance_m=path_length-straight if outcome=='到达' else None,
        max_abs_lateral_m=float(np.max(abs(lateral[clip]))) if normal is not None else None,
        max_abs_yaw_change_deg=float(np.max(abs(yaw[clip]))),
        min_base_actor_gap_m=gap_min[0],min_arm_actor_gap_m=gap_min[1],
        min_robot_actor_gap_m=min(joint_gaps) if joint_gaps else None,min_robot_actor_gap_after_goal_s=closest_t,
        min_robot_environment_gap_m=ext_min,
        obstacle_appearance_after_goal_s=appeared,first_visible_actor_points_after_goal_s=sensed_at,
        obstacle_sample_ranges_after_goal_s=present_ranges,
        command_publisher_sample_counts=controller_sources,
        mppi_state_sample_counts_before_goal_or_cutoff=dict(through_cutoff_states),
        mppi_delivered_crossing_selections_before_goal_or_cutoff=dict(delivered_crossing_selections),
        mppi_delivered_selection_sample_counts_before_goal_or_cutoff=dict(delivered_selections),
        mppi_reported_new_actions_by_obstacle_presence=selected_context,
        mppi_encounter_state_sample_counts=dict(encounter_states),
        mppi_encounter_delivered_mode_sample_counts=dict(encounter_modes),
        mppi_encounter_reported_cycle_ms_p95=float(np.percentile(cycles,95)) if cycles else None,
        near_stop_after_appearance_total_s=sum(b-a for a,b in still),longest_near_stop_after_appearance_s=max([b-a for a,b in still] or [0]),
        near_stop_while_actor_present_total_s=sum(b-a for a,b in during),
        near_stop_ranges_after_goal_s=still, max_joint_change_from_obstacle_appearance_deg=float(arm_change[after].max()) if after.any() else None,
        min_measured_v_after_appearance_mps=float(data['v'][after].min()) if after.any() else None,
        reference_publications=reference_metrics,execution_reference_published_times_after_goal_s=list(reported.values()))
    contact = None
    if contact_gaps and 'state' in violation:
        state = np.asarray(violation['state'])
        boxes = violation.get('actor') or []
        if isinstance(boxes,dict): boxes = [boxes]
        contact = (model.body_spheres(state[5:11],state[:3]),[(box['id'],box['center']+box['size']) for box in boxes])
        witnesses=[]
        for box in boxes:
            exact=box_gaps(contact[0],box);i=int(np.argmin(exact))
            if exact[i]>=0:continue
            j=i-n_fixed
            witnesses.append(dict(actor_id=box['id'],gap_m=float(exact[i]),body='arm' if j>=0 else 'base',
                arm_sphere_index_zero_based=j if j>=0 else None,
                native_arm_link_group_one_based=int(model.link_ids[j])+1 if j>=0 else None,
                native_link_sample_xyz_m=model.local_points[j].tolist() if j>=0 else None,
                sphere_center_m=contact[0][i,:3].tolist(),sphere_radius_m=float(contact[0][i,3]),
                box_center_m=box['center'],box_size_m=box['size']))
        metrics['first_contact_sphere_witnesses']=witnesses
    return SimpleNamespace(label=label, m=metrics, pose=pose, refs=entries, actors=tracks, t=time, gap=gaps,
                           spheres=spheres,split=n_fixed,contact=contact,
                           clip=clip, v=data['v'], side=lateral, arm=arm_change, goal=goal, begin=appeared,
                           actor_ranges=present_ranges, end=end)


def plot(trials, output, name):
    fig, axes=plt.subplots(1,len(trials),figsize=(max(5,4.3*len(trials)),4.6),squeeze=False,sharex=True,sharey=True)
    points = []
    for tr, ax in zip(trials,axes[0]):
        for i, ref in enumerate(tr.refs):
            for line in ref['parts']:
                ax.plot(*line.T,color=ORANGE if i else GRAY,ls='--' if i else ':',lw=2.0,zorder=3)
                points.extend(line)
        p=tr.pose[tr.clip,:2]
        ax.plot(*p.T,c=BLUE,lw=3.,alpha=.75,zorder=2)
        ax.scatter(*p[0],s=35,marker='o',color=BLUE,zorder=5)
        ax.scatter(*tr.goal[:2],s=100,marker='*',color='#ab373c',zorder=6)
        if tr.m['outcome']!='到达':
            ax.scatter(*p[-1],s=55,marker='x',color='#ab373c',zorder=6)
        points.extend(p); points.append(tr.goal[:2])
        for track in tr.actors.values():
            xy=track[:,1:3]
            if np.linalg.norm(xy[-1]-xy[0])>.05:
                ax.plot(*xy.T,color=GREEN,ls='-.',lw=1.3,alpha=.8)
                ax.annotate('',xy=xy[int(len(xy)*.62)],xytext=xy[int(len(xy)*.42)],
                            arrowprops={'arrowstyle':'-|>','lw':1.5,'color':GREEN})
            else:
                x,y=xy[0]; w,h=track[0,4:6]
                ax.add_patch(plt.Rectangle((x-w/2,y-h/2),w,h,edgecolor=GREEN,facecolor=GREEN,alpha=.3))
            points.extend((xy.min(axis=0),xy.max(axis=0)))
        for ref in tr.refs[1:]:
            idx=np.abs(tr.t-ref['at']).argmin()
            ax.scatter(*tr.pose[idx,:2],s=39,facecolor='white',edgecolor=ORANGE,zorder=6)
        ax.set_title(tr.label); ax.grid(alpha=.22); ax.set_aspect('equal',adjustable='box');ax.set_xlabel('世界坐标 X（米）')
    all_points=np.asarray(points); lo=all_points.min(axis=0)-.35; hi=all_points.max(axis=0)+.35
    for ax in axes[0]: ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1])
    axes[0,0].set_ylabel('世界坐标 Y（米）')
    names=[(BLUE,'-','实走轨迹'),(GRAY,':','初始慢层路线'),(ORANGE,'--','后续慢层路线'),(GREEN,'-.','障碍物轨迹或位置')]
    handles=[Line2D([],[],color=c,ls=s,lw=2,label=l) for c,s,l in names]
    handles.append(Line2D([],[],color=ORANGE,ls='',marker='o',mfc='white',label='换路时车的位置'))
    handles.append(Line2D([],[],color='#ab373c',ls='',marker='*',label='目标点'))
    if any(t.m['outcome']!='到达' for t in trials):
        handles.append(Line2D([],[],color='#ab373c',ls='',marker='x',label='记录截止位置'))
    fig.legend(handles=handles,loc='lower center',ncol=min(4,len(handles)),fontsize=9,frameon=False)
    fig.subplots_adjust(left=.10,right=.98,top=.90,bottom=.24,wspace=.15)
    fig.savefig(output/(name+'_paths.png'),dpi=160,bbox_inches='tight');plt.close(fig)
    arm_scene=any('arm' in t.m['scene'] for t in trials)
    nrow=3 if arm_scene else 2
    fig, axes=plt.subplots(nrow,len(trials),figsize=(max(5,4.25*len(trials)),nrow*1.95+.6),
                           sharex=True,sharey='row',squeeze=False)
    for col,tr in enumerate(trials):
        active=tr.clip
        axes[0,col].plot(tr.t[active],tr.v[active],color=BLUE,lw=1.3)
        axes[0,col].axhline(0,color=GRAY,lw=.6)
        for gap_idx,color in enumerate((BLUE,PURPLE)):
            axes[1,col].plot(tr.t[active],tr.gap[active,gap_idx],color=color,lw=1.25)
            at_hit=tr.m['first_violation_actor_gaps_m']
            if at_hit:
                field=('base','arm')[gap_idx]
                axes[1,col].scatter(tr.end,min(g[field] for g in at_hit.values()),color=color,marker='x',zorder=5)
        axes[1,col].axhline(0,color=GRAY,lw=.7)
        if arm_scene and tr.begin is not None:
            after=active & (tr.t>=tr.begin)
            axes[2,col].plot(tr.t[after],tr.arm[after],color=PURPLE,lw=1.3)
        for ax in axes[:,col]:
            for a,b in tr.actor_ranges: ax.axvspan(a,b,facecolor=GREEN,alpha=.09)
            for ref in tr.refs[1:]:ax.axvline(ref['at'],color=ORANGE,lw=1.,ls='--')
            ax.axvline(tr.end,color=GRAY,ls=':',lw=1.2);ax.grid(alpha=.2)
        axes[0,col].set_title(tr.label)
        axes[-1,col].set_xlabel('下发目标后的时间（秒）')
    axes[0,0].set_ylabel('底盘实测速率\n（米/秒，带方向）');axes[1,0].set_ylabel('与障碍物表面距离\n（米）')
    if arm_scene: axes[2,0].set_ylabel('最大关节变化\n（度，自障碍出现）')
    axes[0,0].set_xlim(left=0,right=max(t.end for t in trials)*1.025)
    leg=[Line2D([],[],color=BLUE,label='底盘'),Line2D([],[],color=PURPLE,label='机械臂'),
         plt.Rectangle((0,0),1,1,fc=GREEN,alpha=.20,label='障碍在场'),
         Line2D([],[],color=ORANGE,ls='--',label='发布新参考'),Line2D([],[],color=GRAY,ls=':',label='到达或截止')]
    fig.legend(handles=leg,ncol=len(leg),loc='lower center',fontsize=9,frameon=False)
    fig.subplots_adjust(left=.12,right=.98,top=.91,bottom=.19 if nrow==2 else .15,hspace=.17,wspace=.11)
    fig.savefig(output/(name+'_motion.png'),dpi=160,bbox_inches='tight');plt.close(fig)


def animate(trials, output, name):
    """Use the project's orthographic geometry renderer with the same tested time window as the plots."""
    if len(trials)!=3: raise ValueError('the shared animation supports exactly three panels')
    sys.path.insert(0,str(ROOT/'experiments/rviz_dynamic_sim'))
    import report_moving_comparison as renderer
    key=trials[0].m['scene']
    renderer.SCENES={key:{'arm_head_on':'高处障碍迎面移动','sequence':'先迎面、后横穿',
                          'single_transverse_crossing':'行人横穿','straight_oncoming_pass':'行人迎面'}.get(key,key)}
    renderer.GROUPS={i:t.label for i,t in enumerate(trials)}
    data=[]
    for tr in trials:
        obstacles=defaultdict(list)
        for actor_id,track in tr.actors.items():
            for row in track:
                idx=int(np.searchsorted(tr.t,row[0]))
                obstacles[idx].append((int(actor_id),row[1:7]))
        stats=dict(outcome=tr.m['outcome'].replace('截止未到达','未到达'),obstacle_after_goal_s=tr.begin)
        data.append(dict(stats=stats,base=tr.pose,spheres=tr.spheres,split=tr.split,time=tr.t,
                         end=tr.end,obstacles=obstacles,goal=tr.goal[:2],contact=tr.contact))
    renderer.render(key,data,output/(name+'_playback.gif'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    parser.add_argument('--out',type=Path,default=HERE)
    parser.add_argument('--gif',action='store_true',help='另出底盘和机械臂几何球的俯视、侧视示意图。真实 RViz 录像使用 render_plans.py。')
    parser.add_argument('trials',nargs='+',metavar='图例=实验目录')
    args=parser.parse_args()
    trials=[]
    for item in args.trials:
        label,path=item.split('=',1)
        trials.append(analyze(label,Path(path).resolve()))
    if len({t.m['scene'] for t in trials})!=1: raise ValueError('compare one matched scene per call')
    args.out.mkdir(exist_ok=True,parents=True)
    notes=dict(time='Seconds from auto_goal. First observed scene goal confirmation, first physical violation, or timeout ends the window.',
        safety='Signed sphere-to-solid-box surface gap. Environment also includes walls. Negative for physical overlap.',
        sampling='state and obstacle CSV samples, plus exact first violation gaps if available; no interpolation of unlogged motion.',
        lateral='Perpendicular distance from initial base-to-goal line; yaw unwrapped relative to initial heading.',
        stop='Duration between adjacent samples with |v|<0.025 m/s AND |w|<0.05 rad/s. Totals exclude post-arrival. Also reports overlap with actor presence.',
        reverse='Integral of max(-measured longitudinal v,0) over samples before goal/violation/cutoff, metres.',
        execution='Counts are samples on recorded topics; MPPI counts and reported cycle p95 cover logged obstacle presence. Publisher counts cover goal through cutoff.',
        after_exit='First logged sample after the last actor disappears. Excess = driven distance minus reduction of Euclidean distance to goal. Valid for monitored partial paths and arrivals. Null if final departure is not observed before cutoff (all three actors required in sequence).',
        reference='Paths plotted from native_trajectory ADD polynomial messages. Distance to reference is from measured base position to nearest sampled (approximately 0.04 s apart) XY point until next reference or cutoff, without time/phase alignment. execution_reference is a publication monitor of /planning/trajectory; its times are distinct published routes. Controller acknowledgement is recorded separately in the RViz replay using controller_progress.')
    metrics=dict(definitions=notes,trials=[tr.m for tr in trials])
    (args.out/(args.name+'.json')).write_text(json.dumps(metrics,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    plot(trials,args.out,args.name)
    if args.gif: animate(trials,args.out,args.name)
    for tr in trials:
        m=tr.m
        print(m['label'],m['outcome'],f"{tr.end:.2f}s",f"{m['before_goal_or_cutoff_path_m']:.3f}m",m['min_robot_actor_gap_m'])


if __name__=='__main__':
    main()

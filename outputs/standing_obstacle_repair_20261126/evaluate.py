#!/usr/bin/python3
"""Summarize a private closed-loop trial from measured motion and ground-truth boxes."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

import numpy as np


def evaluate(folder):
    result = json.loads((folder/'result.json').read_text())
    scene = json.loads((folder/'experiment.json').read_text()).get('comparison_scene')
    with (folder/'state.csv').open() as stream:
        state = list(csv.DictReader(stream))
    with (folder/'obstacles.csv').open() as stream:
        boxes = list(csv.DictReader(stream))
    stop = next(i for i,b in enumerate(boxes) if all(float(b[k]) == 0. for k in ('vx','vy','vz')))
    times = np.array([float(s['t']) for s in state])
    xyz = np.array([[float(s[k]) for k in ('x','y','v','w','yaw')] for s in state])
    stopped_at = float(boxes[stop]['t'])
    x,y = (float(boxes[stop][k]) for k in ('x','y'))
    assert all(abs(float(b['x'])-x)<1e-6 and abs(float(b['y'])-y)<1e-6 for b in boxes[stop:])
    assert abs(float(boxes[-1]['t'])-times[-1])<.06
    after = times>=stopped_at
    abreast = np.flatnonzero(after & (xyz[:,0]>=x))
    passed = np.flatnonzero(after & (xyz[:,0]>=x+float(boxes[stop]['size_x'])/2.+.30))
    approach = after & (times <= (times[passed[0]] if len(passed) else times[-1]))
    quiet = np.r_[False, approach & (np.abs(xyz[:,2])<.01) & (np.abs(xyz[:,3])<.05), False]
    changes = np.flatnonzero(quiet[1:] != quiet[:-1]).reshape(-1,2)
    pauses = [float(times[end-1]-times[start]) for start,end in changes]
    tail = times>=times[-1]-5.
    issued = []
    goal_at = None
    planner_finish = None
    route_times = []
    ros_origin = None
    cycles, deadline_rejections = [], 0
    control_events = folder/'evaluated_events_from_bag.jsonl'
    if not control_events.is_file():
        control_events = folder/'control_events.jsonl'
    with control_events.open() as stream:
        for event in map(json.loads,stream):
            if event['kind']=='mppi_full' and 'cycle_ms' in event['data']:
                cycles.append(event['data']['cycle_ms'])
                if event['data'].get('state') in ('planning_deadline_exceeded','delivery_deadline_exceeded'):
                    deadline_rejections += 1
            if event['kind']=='mppi_full' and event['data'].get('state')=='command_delivered':
                issued.append(event)
            if event['kind']=='scene' and event['data'].get('goal_reached') and goal_at is None:
                goal_at = event['data']['sim_time_s'] - result['start_time_s']
            if event['kind']=='planner_finish' and planner_finish is None:
                planner_finish = event['ros_time']
            if event['kind']=='scene' and ros_origin is None:
                ros_origin = event['ros_time']-event['data']['sim_time_s']+result['start_time_s']
            if event['kind']=='native_trajectory' and re.search(r'^action: 1$',str(event['data']),re.M):
                route_times.append(event['ros_time'])
    turns = Counter(e['data'].get('selection') for e in issued)
    route_times = [t-ros_origin for t in route_times]
    new_route = next((t for t in route_times if t > stopped_at),None)
    prior_to_route = after if new_route is None else after & (times<new_route)
    stop_y = np.interp(stopped_at,times,xyz[:,1])
    lateral_delta = np.abs(xyz[:,1]-stop_y)
    first_10cm = np.flatnonzero(after & (lateral_delta >= .10))
    first_arc = next((e['ros_time']-ros_origin for e in issued
                      if e['data'].get('selection')=='obstruction_arc' and e['ros_time']-ros_origin>=stopped_at
                      and abs(e['data']['base_v'])+abs(e['data']['base_w'])>1e-6), None)
    passed_at = float(times[passed[0]]) if len(passed) else None
    return dict(scene=scene,elapsed_s=result['elapsed_s'],person_stays_until_end=True,stopped_at_s=stopped_at,
                passed_at_s=passed_at, passed_after_stop_s=(passed_at-stopped_at if passed_at is not None else None),
                first_abreast_y_m=float(xyz[abreast[0],1]) if len(abreast) else None,
                longest_stationary_pause_until_passing_s=max(pauses,default=0.),
                stationary_pause_definition='measured |v| < 0.01 m/s and |w| < 0.05 rad/s from obstacle rest to pass/end',
                max_abs_lateral_m=float(np.max(abs(xyz[:,1]))),
                max_abs_lateral_while_stopped_m=float(np.max(abs(xyz[after,1]))),
                first_issued_arc_after_stop_at_s=first_arc, first_new_route_after_stop_at_s=new_route,
                max_abs_lateral_before_new_route_m=float(np.max(abs(xyz[prior_to_route,1]))) if prior_to_route.any() else None,
                max_lateral_from_stop_before_new_route_m=float(np.max(lateral_delta[prior_to_route])) if prior_to_route.any() else None,
                first_10cm_lateral_after_stop_s=float(times[first_10cm[0]]-stopped_at) if len(first_10cm) else None,
                min_base_actor_gap_m=result['min_base_box_gap_m'],min_arm_actor_gap_m=result['min_arm_box_gap_m'],
                collision=result['collision_physical'],first_violation=result['first_violation'],
                reached=result['goal_reached'],goal_confirmed_at_s=goal_at,
                planner_finish_at_s=planner_finish-ros_origin if planner_finish is not None else None,
                goal_error_m=result['goal_position_error_m'],
                final_pose=xyz[-1,[0,1,4]].tolist(),last_5s_abs_vmax_mps=float(max(abs(xyz[tail,2]))),
                last_5s_abs_wmax_radps=float(max(abs(xyz[tail,3]))),
                control_event_source=control_events.name,
                status_cycles=len(cycles), cycle_p95_ms=float(np.percentile(cycles,95)) if cycles else None,
                deadline_rejections=deadline_rejections,
                issued_obstacle_arcs=turns.get('obstruction_arc',0),
                issued_command_count=len(issued),robot_section_test='base center > box far edge + 0.30 m; collision / arm checked separately',
                planner=json.loads((folder/'remani_planner_node_executed.json').read_text())['sha256'],
                mppi=json.loads((folder/'whole_body_mppi_executed.json').read_text())['checked'])


def plot_cases(folders, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Rectangle

    font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family':font.get_name(), 'axes.unicode_minus':False})
    names = {'center':'人停在路中央', 'side':'人停在路线旁', 'blocked':'两侧均被挡住'}
    fig, axes = plt.subplots(1,len(folders),figsize=(5*len(folders),4.4),squeeze=False)
    for axis,folder in zip(axes[0], folders):
        stats = evaluate(folder)
        data = np.genfromtxt(str(folder/'state.csv'),names=True,delimiter=',')
        boxes = np.atleast_1d(np.genfromtxt(str(folder/'obstacles.csv'),names=True,delimiter=','))
        last = boxes[-1]
        axis.add_patch(Rectangle((last['x']-.5*last['size_x'],last['y']-.5*last['size_y']),
                                 last['size_x'],last['size_y'],color='#d99b52',alpha=.75,label='障碍最后的站位'))
        axis.plot([0.,3.],[0.,0.],':',color='#89949c',label='原直线路线')
        at = int(np.searchsorted(data['t'],stats['stopped_at_s']))
        axis.plot(data['x'][:at+1],data['y'][:at+1],color='#849baa',lw=2.4,label='障碍停下前')
        axis.plot(data['x'][at:],data['y'][at:],color='#006f72',lw=2.6,label='障碍停下后')
        axis.plot(3.,0.,'*',color='#1f3547',ms=14,label='目标点')
        axis.plot(data['x'][-1],data['y'][-1], 'o',mfc='white',mec='#006f72',ms=6,label='最终车位')
        axis.set_title(names[stats['scene']])
        axis.set(xlim=(-.2,3.5),ylim=(-1.85,1.85),xlabel='前进方向（米）')
        axis.grid(alpha=.2)
        axis.set_aspect('equal',adjustable='box')
    axes[0,0].set_ylabel('横向位置（米）')
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=6,frameon=False)
    fig.tight_layout(rect=(0,.09,1,1))
    fig.savefig(destination,dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs='+',type=Path)
    parser.add_argument('--plot',type=Path)
    options=parser.parse_args()
    for folder in options.folders:
        data=evaluate(folder)
        (folder/'measured_summary.json').write_text(json.dumps(data,indent=2)+'\n')
        print(folder.name,{k:v for k,v in data.items() if k not in ('mppi','planner','robot_section_test')})
    if options.plot:
        plot_cases(options.folders,options.plot)

"""Audit an independently moving, orthogonal crossing from the measured numerical plant."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src/mm_remani/scripts'))
from dynamic_rviz_scene import box_gaps
from mppi.active_arm_model import PiperArmModel
from mppi.native_reference import reference_polynomial


def read_json(path):
    return json.loads(path.read_text())


def trace(path):
    return np.atleast_1d(np.genfromtxt(path, delimiter=',', names=True))


def first_crossing(times, xs, plane):
    for i in range(1, len(xs)):
        if xs[i-1] < plane <= xs[i]:
            return float(times[i-1] + (times[i]-times[i-1]) * (plane-xs[i-1]) / (xs[i]-xs[i-1]))
    return None


def plant_sample(at, state, actors, model):
    positions = [np.interp(at, state['t'], state[k]) for k in ('x', 'y')]
    yaw = np.interp(at, state['t'], np.unwrap(state['yaw']))
    row = dict(t_s=float(at), x_m=float(positions[0]), y_m=float(positions[1]), yaw_rad=float(yaw))
    row['actor_in_scene'] = bool(actors['t'][0] <= at <= actors['t'][-1])
    if not row['actor_in_scene']:
        return row
    actor = {key:[float(np.interp(at, actors['t'], actors[field])) for field in fields]
             for key, fields in [('center', ('x','y','z')), ('size', ('size_x','size_y','size_z'))]}
    q = [np.interp(at, state['t'], state['joint'+str(j)]) for j in range(1, 7)]
    row['actor_y_m'] = actor['center'][1]
    row['actor_y_edges_m'] = [row['actor_y_m'] - actor['size'][1]/2,
                              row['actor_y_m'] + actor['size'][1]/2]
    for name, xyh in [('measured', [*positions,yaw]), ('centerline',[positions[0],0.,0.])]:
        gaps = box_gaps(model.body_spheres(np.asarray(q), np.asarray(xyh)), actor)
        n = len(model.fixed_spheres)
        row[name+'_base_box_gap_m'] = float(min(gaps[:n]))
        row[name+'_arm_box_gap_m'] = float(min(gaps[n:]))
    return row


def decisions(path, origin, crossing_time):
    side = Counter()
    first = {}
    last = {}
    refs = []
    progress = []
    reached = []
    delivered_at_crossing = None
    for line in path.open():
        e = json.loads(line)
        kind, d, t = e['kind'], e['data'], e['ros_time']-origin
        if kind == 'mppi_full' and d.get('state') == 'command_delivered':
            family = d.get('selected_family')
            active = abs(d.get('base_v',0.))+abs(d.get('base_w',0.)) > 1e-6
            if crossing_time is not None and t <= crossing_time:
                delivered_at_crossing = dict(t_s=t, mode=d.get('mode'), reference_source=d.get('reference_source'),
                                             selected_family=family, base_v_mps=d.get('base_v'), base_w_radps=d.get('base_w'))
            if family in ('right','left') and d.get('base_obstruction_search') and active and d.get('mode') != 'obstacle_retry_brake':
                side[family] += 1
                first.setdefault(family,t)
                last[family] = t
        if kind == 'native_trajectory':
            msg = yaml.safe_load(d) if isinstance(d,str) else d
            if msg['action'] != 1 or not msg['trajectory']:
                continue
            decoded = SimpleNamespace(singul=msg['singul'],trajectory=[SimpleNamespace(**p) for p in msg['trajectory']])
            xy = reference_polynomial(decoded)[:,1:3]
            stamp = msg['header']['stamp']
            ns = int(stamp['secs'])*10**9+int(stamp['nsecs'])
            refs.append(dict(published_s=t, stamp_ns=ns, segment_id=int(msg['trajectory_id']), gear=int(msg['singul']),
                             min_y_m=float(np.min(xy[:,1])), max_y_m=float(np.max(xy[:,1])),
                             max_abs_y_m=float(np.max(np.abs(xy[:,1]))),
                             base_arc_length_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum())))
        if kind == 'controller_progress' and d[0]:
            progress.append((t, round(d[0]*1e9)))
        if kind == 'scene' and d.get('goal_reached'):
            reached.append(d['sim_time_s']+1000.-origin)
    for r in refs:
        r['first_matching_progress_s'] = next((t for t,ns in progress if abs(ns-r['stamp_ns'])<=1),None)
    return dict(nonzero_delivered_special_arcs=dict(side),first_delivered_arc_s=first,
                last_delivered_arc_s=last, remani_published_references=refs,
                last_delivered_command_at_or_before_crossing=delivered_at_crossing,
                first_reported_goal_s=min(reached,default=None))


def analyze(p):
    result = read_json(p/'result.json')
    if result['start_time_s'] is None:
        raise ValueError('trial did not start')
    model = PiperArmModel.from_parameters(read_json(p/'runtime_vehicle_params.json')['remani_planner_node'])
    state, actors = trace(p/'state.csv'), trace(p/'obstacles.csv')
    if len(actors)<2 or len(np.unique(actors['id']))!=1 or np.ptp(actors['x'])>1e-6 or max(abs(actors['vx']))>1e-6:
        raise ValueError('requires exactly one actor crossing at a fixed world x')
    if not (np.all(actors['vy']>0) or np.all(actors['vy']<0)):
        raise ValueError('requires continuous, one-direction lateral motion')
    x = actors['x'][0]
    center = first_crossing(actors['t'], actors['y']*np.sign(actors['vy'][0]),0.)
    through = first_crossing(state['t'], state['x'], x)
    samples = [plant_sample(t,state,actors,model) for t in state['t'] if actors['t'][0] <= t <= actors['t'][-1]]
    if not samples:
        raise ValueError('no simultaneous actor and vehicle samples')
    deviation = np.where((state['t'] >= actors['t'][0]) & (np.abs(state['y']) >= .15))[0]
    peak = np.argmax(np.abs(state['y']))
    crossing = plant_sample(through,state,actors,model) if through is not None else None
    blocked = [s for s in samples if s['centerline_base_box_gap_m']<0.]
    spheres = model.fixed_spheres
    fixed_y_span = [float(min(spheres[:,1]-spheres[:,3])), float(max(spheres[:,1]+spheres[:,3]))]
    excursions = []
    for t,y in zip(state['t'],state['y']):
        if abs(y) < .15:
            continue
        side = 'left' if y>0 else 'right'
        if not excursions or excursions[-1]['side']!=side:
            excursions.append(dict(side=side,first_at_15cm_s=float(t)))
    return dict(trial=p.name, actor_x_m=float(x), actor_first_record_s=float(actors['t'][0]),
                actor_last_record_s=float(actors['t'][-1]),actor_center_crosses_y0_s=center,
                actor_first_record_y_m=float(actors['y'][0]), actor_last_record_y_m=float(actors['y'][-1]),
                actor_first_record_y_edges_m=[float(actors['y'][0]-actors['size_y'][0]/2),
                                              float(actors['y'][0]+actors['size_y'][0]/2)],
                straight_base_spheres_y_extent_m=fixed_y_span,
                number_of_controlled_actors=1, initial_path_y_m=0., lateral_excursion_sides=excursions,
                cumulative_world_x_backtracking_m=float(-np.minimum(np.diff(state['x']),0.).sum()),
                first_lateral_departure_15cm=plant_sample(state['t'][deviation[0]],state,actors,model) if len(deviation) else None,
                max_lateral_excursion=plant_sample(state['t'][peak],state,actors,model),
                robot_first_crosses_actor_x=crossing,
                minimum_centerline_clearance_sample=min(samples,key=lambda s:s['centerline_base_box_gap_m']),
                centerline_penetration_sample_count=len(blocked),
                first_centerline_penetration_s=blocked[0]['t_s'] if blocked else None,
                last_centerline_penetration_s=blocked[-1]['t_s'] if blocked else None,
                scan_trace_step_s=float(np.median(np.diff(state['t']))),
                end_state_xy=[float(state['x'][-1]),float(state['y'][-1])],
                controller=decisions(p/'control_events.jsonl',1000.+result['start_time_s'],through),
                result={k:result.get(k) for k in ['completed','goal_reached','collision_physical','first_violation',
                        'goal_position_error_m','base_path_length_m','min_base_box_gap_m','min_arm_box_gap_m','min_external_gap_m']},
                interpretation='Centerline counterfactual keeps measured world x, time and six arm angles, places the base on y=0 facing +x, and uses the physical plant sphere/AABB model. It tests lateral clearance at the observed timing, not a new closed-loop run. Negative gap indicates overlap.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    args=parser.parse_args()
    result=analyze(args.trial)
    output=args.trial/'detour_audit.json'
    output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(output)

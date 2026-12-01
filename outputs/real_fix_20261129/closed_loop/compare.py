"""Report measured clearance, motion and actual planner completion from finished loopback runs."""
import csv
import json
from pathlib import Path

import numpy as np
import rosbag

out = Path(__file__).resolve().parent
ws = out.parents[2]
older = ws/'outputs/realtime_detour_20261128'

def read(path):
    return json.loads(path.read_text())

def summarize(run, metrics=None):
    result = read(run/'result.json')
    session = read(run/'session.json')
    definition = read(run/'experiment.json')
    assert session['hardware_connected'] is False and definition['hardware_connected'] is False
    assert definition['master'] == 'http://127.0.0.1:11466'
    assert definition['command_topics'] == ['/sim/cmd_vel','/sim/joint_ctrl_single']
    with (run/'state.csv').open() as f:
        poses = list(csv.DictReader(f))
    with rosbag.Bag(str(run/'planning.bag')) as bag:
        finish = [m.data for _,m,_ in bag.read_messages(['/planning/finish']) if m.data]
    summary = dict(simulated=True, duration_s=result['elapsed_s'], numerical_goal_reached=result['goal_reached'],
              formal_finish=bool(finish), collision=result['collision_physical'],
              final_error_m=result['goal_position_error_m'], min_base_person_m=result['min_base_box_gap_m'],
              min_arm_person_m=result['min_arm_box_gap_m'], max_abs_path_side_y_m=max(abs(float(p['y'])) for p in poses),
              final_speed_m_s=float(poses[-1]['v']),final_x_m=float(poses[-1]['x']),final_y_m=float(poses[-1]['y']),
              actual_scripts=read(run/'whole_body_mppi_executed.json')['checked'])
    if metrics and metrics.exists():
        detail=read(metrics)
        if 'latency_from_appearance_s' in detail:
            latency=detail['latency_from_appearance_s']
            summary.update(first_obstacle_action_after_appearance_s=latency['first_obstacle_brake_or_delivered_search_s'],
                first_measured_forward_and_turn_after_appearance_s=latency['first_measured_forward_and_turn_s'],
                passage=detail['passage'], formal_finish_scene_s=detail['finished_s'] if detail['formal_finish'] else None)
    return summary

cases = dict(parent_center_1=(older/'standing_final',older/'checks/standing_final.json'),
             parent_center_2=(older/'standing_repeat',older/'checks/standing_repeat.json'),
             parent_reversal=(older/'reversal_final',older/'checks/reversal_final.json'),
             historical_blocked_older_kernel=(older/'blocked_rolling', None),
             initial_reversal=(out/'reversal',out/'reversal_metrics.json'),
             initial_center=(out/'center_frozen',out/'center_metrics.json'),
             initial_blocked=(out/'blocked',None),
             final_reversal=(out/'final_reversal',out/'final_reversal_metrics.json'),
             final_center=(out/'final_center',out/'final_center_metrics.json'),
             final_blocked=(out/'final_blocked',None),
             frozen_route_center_a=(out/'frozen_route_center_a',out/'frozen_route_center_a_metrics.json'),
             frozen_route_reversal=(out/'frozen_route_reversal',out/'frozen_route_reversal_metrics.json'),
             frozen_route_blocked=(out/'frozen_route_blocked',None),
             frozen_route_center_b=(out/'frozen_route_center_b',out/'frozen_route_center_b_metrics.json'))
result={label:summarize(run,detail) for label,(run,detail) in cases.items()
        if (run/'planning_bag_metadata.json').exists()}
(out/'closed_loop_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print({key:(val['formal_finish'],val['collision'],round(val['max_abs_path_side_y_m'],3)) for key,val in result.items()})

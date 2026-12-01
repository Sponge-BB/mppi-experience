#!/usr/bin/python3
"""Compare the historical and migrated runs, using their original ROS logs."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import yaml


HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / 'rviz_dynamic_sim/results/moving_arm_multi_20261119'
SCENES = ('arm_head_on', 'multi_crossing')
GROUPS = ('native', 'mppi_arm', 'mppi_frozen')
NUMBER = r'([0-9.]+)'
PIPELINE = re.compile(r'\[GridMap\]\[pipeline\].*?occ=(\d+) avg/max=' + NUMBER +
                      '/' + NUMBER + r'ms esdf=(\d+) compute_avg/max=' + NUMBER +
                      '/' + NUMBER + r'ms main_commit_avg/max=' + NUMBER + '/' + NUMBER + 'ms')
REPAIR = re.compile(r'\[FSM\]\[DynamicLatency\] repair=(\w+) seed=(\w+) wall=' +
                    NUMBER + 'ms event_to_result=' + NUMBER + 'ms')


def read_json(path):
    return json.loads(path.read_text())


def map_stats(rows):
    # Each line contains window means rounded by the original producer.
    def weighted(count, mean):
        total = sum(r[count] for r in rows)
        return round(sum(r[count] * r[mean] for r in rows) / total, 3) if total else None

    return dict(windows=len(rows), occupancy_n=int(sum(r[0] for r in rows)),
                occupancy_mean_ms=weighted(0, 1), esdf_n=int(sum(r[3] for r in rows)),
                esdf_worker_mean_ms=weighted(3, 4), esdf_commit_mean_ms=weighted(3, 6))


def analyze_trial(path):
    info = read_json(path / 'experiment.json')
    session = read_json(path / 'session.json')
    result = read_json(path / 'result.json')
    if (session['reason'] != 'plant_finished' or result['error'] is not None
            or info['hardware_connected'] is not False or session['hardware_connected'] is not False):
        raise ValueError(f'Incomplete or unexpected run in {path}')
    if info['master'] != 'http://127.0.0.1:11466' or info['command_topics'] != [
            '/sim/cmd_vel', '/sim/joint_ctrl_single']:
        raise ValueError(f'Unexpected ROS graph in {path}')
    events = [json.loads(row) for row in (path / 'control_events.jsonl').read_text().splitlines()]
    goal = next(e['ros_time'] for e in events if e['kind'] == 'auto_goal')
    first_reference = next((e['ros_time'] for e in events if e['kind'] == 'execution_reference'
                            and e['data']['action'] == 1 and e['ros_time'] >= goal), None)
    terminal = next((e['ros_time'] for e in events if e['kind'] == 'scene' and e['ros_time'] >= goal
                     and (e['data'].get('failure') or e['data'].get('goal_reached'))), None)
    if terminal is None and (result['first_violation'] or result['goal_reached']):
        raise ValueError(f'Terminal scene event missing in {path}')
    delivered = [e['data']['cycle_ms'] for e in events if e['kind'] == 'mppi_status'
                 and e['data']['state'] == 'command_delivered' and e['ros_time'] >= goal
                 and (terminal is None or e['ros_time'] < terminal)]
    logs = [p for p in (path / 'roslog').glob('*/remani_planner_node-*-stdout.log')
            if p.parent.name != 'latest']
    if len(logs) != 1:
        raise ValueError(f'Expected one planner stdout in {path}')
    log = logs[0].read_text(errors='replace')
    windows = [list(map(float, m.groups())) for m in PIPELINE.finditer(log)]
    if not windows:
        raise ValueError(f'Map timing windows missing in {path}')
    counts = session['counts']
    repairs = [dict(result=m[1], seed=m[2], wall_ms=float(m[3]), event_to_result_ms=float(m[4]))
               for m in REPAIR.finditer(log)]
    data = dict(reason=result['reason'], goal_reached=result['goal_reached'],
                collision=result['collision_physical'], first_violation_s=(
                    result['first_violation']['t'] if result['first_violation'] else None),
                wall_s=session['wall_s'], peak_graph_rss_mib=session['peak_graph_rss_mib'],
                sampled_delivered_n=len(delivered),
                sampled_delivered_p50_ms=round(float(np.percentile(delivered, 50)), 3) if delivered else None,
                sampled_delivered_p95_ms=round(float(np.percentile(delivered, 95)), 3) if delivered else None,
                sampled_delivered_cycle_ms=delivered,
                goal_to_first_reference_sim_ms=(round((first_reference - goal) * 1000, 3)
                                                if first_reference is not None else None),
                full_session_mppi_counts={k[5:]: v for k, v in counts.items() if k.startswith('mppi:')},
                dynamic_repair_wall=repairs, map=map_stats(windows))
    return data, windows


def analyze_suite(directory):
    data = {}
    all_windows = []
    for scene in SCENES:
        for group in GROUPS:
            row, windows = analyze_trial(directory / scene / group)
            data[f'{scene}/{group}'] = row
            all_windows.extend(windows)
    return dict(trials=data, map=map_stats(all_windows))


def check_parameters(old_suite, new_suite):
    differences = {}
    for scene in SCENES:
        for group in GROUPS:
            key = f'{scene}/{group}'
            old, new = [yaml.safe_load((d / key / 'parameters.yaml').read_text()) for d in (old_suite, new_suite)]
            changed = {}
            for name in sorted(set(old) | set(new)):
                if old.get(name) == new.get(name):
                    continue
                if name == '/robot_description':
                    alias = 'meshes/arm/dae/base_link.stl'
                    checked_alias = old[name].replace(alias, 'meshes/arm/base_link.stl') == new[name]
                    changed[name] = {'base_mesh_alias_only': checked_alias}
                else:
                    changed[name] = {'old': old.get(name), 'new': new.get(name)}
            old_info, new_info = [read_json(d / key / 'experiment.json') for d in (old_suite, new_suite)]
            setup = {k: [old_info.get(k), new_info.get(k)] for k in set(old_info) | set(new_info)
                     if old_info.get(k) != new_info.get(k)}
            differences[key] = {'parameters': changed, 'experiment': setup}
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old', type=Path, default=OLD)
    parser.add_argument('--new', type=Path, default=HERE / 'trials')
    parser.add_argument('--old-only', action='store_true')
    parser.add_argument('--out', type=Path, default=HERE / 'comparison.json')
    args = parser.parse_args()
    report = dict(method={
        'mppi': 'Goal publication to first recorded terminal scene or duration. Only command_delivered samples. '
                'Monotonic wall time through simulated command publication; original logger samples at state changes or after 0.2 s.',
        'map': 'Whole-session GridMap pipeline windows weighted by their sample counts, including startup and any post-contact freeze. '
               'Input means were rounded to 0.01 ms before accumulation. Different robot paths may change work.',
        'slow_layer': 'DynamicLatency wall uses ROS WallTime; event_to_result uses SteadyTime and includes preceding wait/retries. '
                      'First executed reference interval uses simulated ROS time. One run per scene/group/device.',
        'counts': 'Full session counts use all received MPPI statuses, including startup and after contact.',
    }, old=analyze_suite(args.old))
    if not args.old_only:
        report['new'] = analyze_suite(args.new)
        report['setup_differences'] = check_parameters(args.old, args.new)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    for name in ('old', 'new'):
        if name in report:
            print(name, report[name]['map'])
            for trial, row in report[name]['trials'].items():
                print(trial, row['reason'], row['sampled_delivered_n'], row['sampled_delivered_p50_ms'],
                      row['sampled_delivered_p95_ms'], row['goal_to_first_reference_sim_ms'])


if __name__ == '__main__':
    main()

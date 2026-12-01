"""Compare repeated closed loops and verify which planner actually ran."""
import argparse
import hashlib
import json
from pathlib import Path

out = Path(__file__).resolve().parent
workspace = out.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--version', default='20261127-120543-detour-observed-pass-identity')
parser.add_argument('--prefix', default='release')
parser.add_argument('--trials', type=Path, help='Optional JSON mapping of case and repeat to a recorded trial folder')
args = parser.parse_args()
version = workspace / 'rollback' / args.version / 'files.json'
archive = {r['path']:r.get('sha256') for r in json.loads(version.read_text())}
cases = ('side_1','side_2','center_1','center_2','passing_1','blocked_1')
names = {'center':'路中央停人','side':'路旁停人','passing':'横穿后走开','blocked':'两侧封堵'}
rows = []
record_hashes = {}
trial_dirs = json.loads(args.trials.read_text()) if args.trials else {}
for case in cases:
    scene,index = case.split('_')
    trial = out/trial_dirs.get(case,args.prefix+'_'+case)
    data=json.loads((trial/'checked_summary.json').read_text())
    result=json.loads((trial/'result.json').read_text())
    record=json.loads((trial/'experiment.json').read_text())
    log=json.loads((trial/'session.json').read_text())
    assert record['hardware_connected'] is False and record['master']=='http://127.0.0.1:11466'
    assert log['hardware_connected'] is False and result['completed']
    assert set(record['command_topics'])=={'/sim/cmd_vel','/sim/joint_ctrl_single'}
    for f in ('remani_planner_node_executed','whole_body_mppi_executed'):
        runtime=json.loads((trial/(f+'.json')).read_text())['checked']
        for path,digest in runtime.items():
            assert digest==hashlib.sha256((workspace/path).read_bytes()).hexdigest(), path
            if path in archive: assert archive[path]==digest, path
    finish = any(e['publisher']=='/remani_planner_node' and e['value'] for e in data['finish_messages'])
    if scene=='blocked':
        acceptable=(not result['goal_reached'] and not finish and not data.get('passed_at_s')
                    and data['last_5s_abs_vmax_mps']<.01 and data['last_5s_abs_wmax_radps']<.05)
    else:
        acceptable=result['goal_reached'] and finish and (scene=='passing' or data.get('passed_at_s') is not None)
    hashes = {}
    for name in ('experiment.json','result.json','session.json','parameters.yaml','control_events.jsonl',
                 'state.csv','obstacles.csv','planning.bag','checked_summary.json',
                 'remani_planner_node_executed.json','whole_body_mppi_executed.json','mm_controller_node_executed.json'):
        digest = hashlib.sha256()
        with (trial/name).open('rb') as data_file:
            for block in iter(lambda:data_file.read(1<<20),b''):
                digest.update(block)
        hashes[name] = digest.hexdigest()
    record_hashes[trial.name] = hashes
    rows.append(dict(trial=trial.name,scene=names[scene],run=int(index),elapsed_s=result['elapsed_s'],
        measured_reached=result['goal_reached'],planner_finished=finish,
        collision=result['collision_physical'],pass_s=data.get('passed_after_stop_s'),
        side_before_next_route_m=data.get('max_lateral_from_stop_before_new_route_m'),
        longest_pause_s=data.get('longest_stationary_pause_until_passing_s'),
        measured_pass_speed_mps=data.get('measured_abs_speed_mean_stop_to_pass_mps'),
        first15_reversals=data['first_15s_or_new_route_reversals'],
        min_base_gap_m=result['min_base_box_gap_m'],min_arm_gap_m=result['min_arm_box_gap_m'],
        goal_error_m=result['goal_position_error_m'],meets_scenario=bool(acceptable and not result['collision_physical'])))
(out/'闭环验收.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
(out/'录包校验.json').write_text(json.dumps(dict(version=args.version,sha256=record_hashes),indent=2)+'\n')
print(json.dumps(rows,ensure_ascii=False,indent=2))

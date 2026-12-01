#!/usr/bin/python3
"""Audit the twelve matched runs, visual evidence, executed authority and data paths."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from compare_trials import analyze

ROOT = Path(__file__).resolve().parent.parent
SCENES = ('crossing','headon','arm_moving','sequence')
GROUPS = ('native','current','candidate')


def hashed(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):h.update(block)
    return h.hexdigest()


def check_run(scene,group,relative,movie,edition):
    trial=ROOT/relative
    info=json.loads((trial/'experiment.json').read_text())
    meta=json.loads((trial/'planning_bag_metadata.json').read_text())
    result=json.loads((trial/'result.json').read_text())
    assert meta['presentation_ready'] and not meta['missing_reference_events']
    assert not (trial/'planning.bag.active').exists()
    assert info['comparison_scene']==scene and info['comparison_group']==('current-native' if group=='native' else 'mppi')
    assert result['integration_step_s']==.005 and result['measurement_delay_s']==.02
    assert result['sensor_model']=='mid360' and result['elapsed_s']>=94.9
    assert info['sampled_search_visualization']['parameters']['visualize_search']
    playback=edition if group=='candidate' and edition else group
    bag=(ROOT/'review/records'/scene/(playback+'.bag'))
    assert bag.is_symlink() and bag.resolve()==(trial/'planning.bag').resolve()
    assert (bag.parent/(playback+'_routes.bag')).stat().st_size>1000
    with Image.open(ROOT/movie) as gif:
        assert gif.n_frames>4
        frames=gif.n_frames
    m=analyze(group,trial).m
    assert m['goal_pose']==[3.,0.,0.] and m['obstacle_appearance_after_goal_s'] is not None
    with (trial/'control_events.jsonl').open() as f: events=[json.loads(l) for l in f]
    goal=next(e['ros_time'] for e in events if e['kind']=='auto_goal')
    expected='/native_execution' if group=='native' else '/whole_body_mppi'
    sources={kind:sorted({e['data'][-1] for e in events if e['kind']==kind}) for kind in ('issued_base','issued_arm')}
    assert all(v==[expected] for v in sources.values()),(trial,sources)
    start=m['obstacle_appearance_after_goal_s']
    last=m['last_actor_gone_after_goal_s']
    end=min(m['window_end_after_goal_s'],last if last is not None else float('inf'))
    controls=[e['data'] for e in events if e['kind']=='mppi_full' and start<=e['ros_time']-goal<=end]
    delivered=[d for d in controls if d.get('state')=='command_delivered' and d.get('cycle_ms') is not None]
    solver=np.array([d['solve_ms'] for d in delivered if d.get('solve_ms') is not None],dtype=float)
    failed=sum('deadline' in str(d.get('state','')) for d in controls)
    phases=meta['stages_first_s']
    assert all(t is not None for t in phases.values()),(trial,phases)
    for k in ('loaded_search_library.json',):
        if 'path_search_candidate' in info:
            live=json.loads((trial/k).read_text());assert live['sha256']==info['path_search_candidate']['sha256']
    metrics={k:m[k] for k in ('outcome','window_end_after_goal_s','first_scene_goal_confirmed_after_goal_s',
        'before_goal_or_cutoff_path_m','goal_error_at_window_end_m','min_base_actor_gap_m','min_arm_actor_gap_m',
        'min_robot_actor_gap_m','min_robot_environment_gap_m','max_abs_lateral_m','reverse_distance_m',
        'longest_near_stop_after_appearance_s','path_after_last_actor_gone_m','extra_path_after_last_actor_gone_m',
        'first_violation_after_goal_s','last_actor_gone_after_goal_s')}
    controller_hash=None
    if group!='native':
        record=json.loads((trial/'whole_body_mppi_executed.json').read_text())['checked']
        controller_hash=next(value for key,value in record.items() if key.endswith('mppi/active_arm_mppi.py'))
        if group=='candidate':
            assert record==info['mppi_tree_sha256']
    return dict(run=relative,movie=movie,frames=frames,sources=sources,controller_sha256=controller_hash,first_stage_times_ros_s=phases,
                bag_reference_count=meta['reference_events_recorded'],metrics=metrics,
                fast_layer_obstacle_window=dict(delivered=len(delivered),reported_deadlines=failed,
                solve_p95_ms=round(float(np.percentile(solver,95)),1) if len(solver) else None,
                accepted_cycle_p95_ms=round(float(np.percentile([d['cycle_ms'] for d in delivered],95)),1) if delivered else None))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('selection',type=Path,help='scene -> group -> [trial, RViz GIF]')
    parser.add_argument('--edition', choices=('v3','v4','v5'),help='audit a saved playback revision')
    args=parser.parse_args();selected=json.loads(args.selection.read_text())
    assert set(selected)==set(SCENES)
    summaries={}
    for scene in SCENES:
        assert set(selected[scene])==set(GROUPS)
        summaries[scene]={group:check_run(scene,group,*selected[scene][group],args.edition) for group in GROUPS}
    for group in ('current','candidate'):
        assert len({runs[group]['controller_sha256'] for runs in summaries.values()})==1
    suffix='_'+args.edition if args.edition else ''
    (ROOT/'analysis'/('comparison_manifest'+suffix+'.json')).write_text(json.dumps(summaries,ensure_ascii=False,indent=2)+'\n')
    paths=set()
    for groups in summaries.values():
        for run in groups.values():
            path=ROOT/run['run']
            for name in ('planning.bag','planning_bag_metadata.json','state.csv','obstacles.csv','sensor_visibility.csv',
                       'control_events.jsonl','launch.log','experiment.json','parameters.yaml','trial.launch','result.json',
                       'loaded_search_library.json','native_graph_audit.json','whole_body_mppi_executed.json'):
                if (path/name).is_file():paths.add(path/name)
            paths.add(ROOT/run['movie'])
    tsv=ROOT/('evidence_sha256'+suffix+'.tsv')
    with tsv.open('w') as f:
        print('sha256\tbytes\tpath',file=f)
        for p in sorted(paths):print(hashed(p),p.stat().st_size,p.relative_to(ROOT),sep='\t',file=f)
    print('Audited',sum(map(len,summaries.values())),'trials and',len(paths),'evidence files.')


if __name__=='__main__':main()

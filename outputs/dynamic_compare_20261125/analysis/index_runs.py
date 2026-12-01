#!/usr/bin/env python3
"""Collect all finished candidate and baseline trials, including incomplete preflights."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from compare_trials import analyze

HERE = Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path,default=HERE.parent)
    parser.add_argument('--out',type=Path,default=HERE/'all_trials.json')
    args=parser.parse_args()
    base=args.suite.resolve()
    signature=hashlib.sha256((HERE/'compare_trials.py').read_bytes()+Path(__file__).read_bytes()).hexdigest()
    existing = json.loads(args.out.read_text()) if args.out.is_file() else {}
    known = existing.get('runs',{}) if existing.get('code_sha256')==signature else {}
    records = {}
    for section in ('baseline','runs','rviz_runs','repeats'):
        for file in sorted((base/section).rglob('result.json')):
            root=file.parent
            key=str(root.relative_to(base))
            if not (root/'control_events.jsonl').is_file(): continue
            last=max((root/name).stat().st_mtime_ns for name in ('result.json','state.csv','obstacles.csv','control_events.jsonl'))
            if key in known and known[key]['last_data_ns']==last:
                records[key]=known[key]
                continue
            result=json.loads(file.read_text())
            if result.get('start_time_s') is None:
                value=dict(valid_for_encounter_comparison=False,reason='未启动仿真试次')
            elif result.get('appearance_time_s') is None:
                value=dict(valid_for_encounter_comparison=False,reason='未出现障碍')
            else:
                metrics=analyze(key,root).m
                value=dict(valid_for_encounter_comparison=True,metrics=metrics)
            value['last_data_ns']=last
            records[key]=value
    args.out.parent.mkdir(exist_ok=True,parents=True)
    tmp=args.out.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(code_sha256=signature,runs=records),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(args.out)
    repeat_pairs={}
    interesting=('outcome','window_end_after_goal_s','goal_error_at_window_end_m','before_goal_or_cutoff_path_m',
                 'min_base_actor_gap_m','min_arm_actor_gap_m','max_abs_lateral_m','reverse_distance_m',
                 'near_stop_after_appearance_total_s','extra_path_after_last_actor_gone_m',
                 'mppi_delivered_selection_sample_counts_before_goal_or_cutoff')
    for key,row in records.items():
        if 'metrics' not in row:continue
        separate=re.fullmatch(r'rviz_runs/repeats/(current|v3|v4|v5)_(.+)_(\d+)',key)
        revision=re.fullmatch(r'(runs/.+)-r([2-9]\d*)',key)
        if separate:
            if separate[1]=='v3':
                scene={'crossing':'crossing-yield','arm_moving':'arm-moving'}.get(separate[2],separate[2])
                formal='runs/'+scene+'-v3-r1'
            else:
                formal='rviz_runs/'+separate[1]+'/'+separate[2]
        elif revision:
            formal=revision[1]+'-r1'
        else:continue
        pair={'repeat':{k:row['metrics'][k] for k in interesting},'formal_run_directory':formal}
        if formal in records and 'metrics' in records[formal]:
            pair['formal']={k:records[formal]['metrics'][k] for k in interesting}
        repeat_pairs[key]=pair
    rpt=args.out.with_name('repeat_trials.json')
    temp=rpt.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(repeats=repeat_pairs),ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(rpt)
    for k,r in records.items():
        if k in known and r['last_data_ns']==known[k]['last_data_ns']: continue
        m=r.get('metrics',{})
        print(k, r.get('reason',m.get('outcome')),m.get('before_goal_or_cutoff_path_m'))


if __name__=='__main__':
    main()

#!/usr/bin/python3
"""Summarize actual delivered whole-body commands, measured-source stamps, and ROS input delivery."""
from pathlib import Path
import csv,json,re
from collections import Counter

HERE=Path(__file__).resolve().parent
root=HERE.parents[1]/'rviz_runs'
paths=[root/'v5'/s for s in ('crossing','headon','sequence','arm_moving')]+[root/'repeats'/s for s in ('v5_crossing_2','v5_arm_moving_2')]

def examine(path):
    def load(name):return json.loads((path/name).read_text())
    result=load('result.json');off=1000.+result['start_time_s']
    states=Counter();selections=Counter();periods=[];last=None
    timing=[]
    for line in (path/'control_events.jsonl').open():
        event=json.loads(line)
        if event['kind']!='mppi_full':continue
        data=event['data'];t=event['ros_time']-off;states[data['state']]+=1
        if data['state']!='command_delivered':continue
        key=data.get('selection',data.get('mode','unknown'))
        selections[key]+=1
        if key=='overhead_arm_retraction':
            proof=data.get('upper_return_support')
            if not last:
                pkt=dict(first=t,last=t,delivered=0,first_world_proof=proof,release=None,
                         proof_age_at_first_log_s=None if not proof else event['ros_time']-proof['stamp'])
                periods.append(pkt)
            pkt=periods[-1];pkt['delivered']+=1;pkt['last']=t
            if proof:timing.append(dict(source_stamp=proof['stamp'],upper=proof['high_points'],lower=proof['low_points']))
            last=True
        else:
            if last:
                periods[-1]['release']=dict(t=t,next_mode=key)
            last=False
    rows=[]; src=path/'input_connection.jsonl'
    if src.exists():
        rows=[json.loads(l) for l in src.open()]
    max_values={}
    for topic in ('/sim/cloud','/tf','/tf_static'):
        rec=[v['mppi_subscriber_buses'].get(topic,[]) for v in rows]
        max_values[topic]=dict(max_received_messages=max((sum(z[2] for z in group) for group in rec),default=None),
                               max_received_bytes=max((sum(z[1] for z in group) for group in rec),default=None),
                               ever_connected=any(z[-1] for group in rec for z in group))
    errors=[]
    for log in (path/'roslog/latest').glob('whole_body_mppi-*'):
        if not log.is_file():continue
        for line in log.open(errors='replace'):
            if re.search('bad callback|Traceback|ERR.*(extrapolat|transform|TF)|uncaught exception',line,re.I):
                errors.append(line.strip()[:250])
    with (path/'sensor_visibility.csv').open() as f:
        visible=[float(r['stamp_ros_s'])-off for r in csv.DictReader(f) if int(r['actor_visible_points'])>0]
    with (path/'obstacles.csv').open() as f:
        truth=list(csv.DictReader(f))
    exit_time=float(truth[-1]['t']) if truth else None
    return dict(trial=str(path),goal_reached=result['goal_reached'],goal_position_error_m=result['goal_position_error_m'],
                collision_physical=result['collision_physical'],min_arm_box_gap_m=result['min_arm_box_gap_m'],min_base_box_gap_m=result['min_base_box_gap_m'],
                actual_delivered_commands=sum(selections.values()),selection_counts=dict(selections),delivery_states=dict(states),
                final_visible_t=max(visible,default=None),last_actor_truth_t=exit_time,
                protection_periods=periods,distinct_source_stamps=len({z['source_stamp'] for z in timing}),
                protected_commands=selections['overhead_arm_retraction'], 
                high_point_range=[min((v['upper'] for v in timing),default=None),max((v['upper'] for v in timing),default=None)],
                tcp_samples=len(rows),mppi_input=max_values,mppi_log_errors=errors,
                note='Callbacks discard missing/stale transforms without per-frame logging. TCP connection statistics show transport. A positive admission additionally proves timestamped world transformation and arm-column geometry passed on its source scan.')
report={'results':{str(x.relative_to(root)):examine(x) for x in paths if (x/'session.json').exists() and (x/'result.json').exists()}}
(HERE/'closed_loop_audit.json').write_text(json.dumps(report,indent=2)+'\n')
for key,d in report['results'].items():
    print(key, d['goal_reached'],d['collision_physical'],d['protected_commands'],[(round(e['first'],2),round(e['last'],2)) for e in d['protection_periods']], d['mppi_input']['/sim/cloud']['max_received_messages'])

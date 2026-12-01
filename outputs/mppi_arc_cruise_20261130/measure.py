"""Metrics from the full bag windows and complete closed-loop ground truth."""
from pathlib import Path
import csv, json, statistics, hashlib
from collections import Counter
out=Path(__file__).resolve().parent
ws=out.parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(x,path):path.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def indicators(commands):
    if not commands:return {}
    w=[a[2] for a in commands if abs(a[2])>=.15]
    pairs=[(a,b) for a,b in zip(commands,commands[1:]) if 0.<b[0]-a[0]<.225]
    return dict(n=len(commands),mean_abs_v_mps=statistics.mean(abs(a[1]) for a in commands),
                mean_signed_v_mps=statistics.mean(a[1] for a in commands),
                nontrivial_steering_reversals=sum(a*b<0 for a,b in zip(w,w[1:])),
                adjacent_reversals=sum(a[2]*b[2]<0 for a,b in pairs),
                abrupt_adjacent_reversals=sum(a[2]*b[2]<0 and abs(a[2]-b[2])>=.20 for a,b in pairs),
                max_adjacent_change_w=max((abs(b[2]-a[2]) for a,b in pairs),default=0))
def replay(path):
    j=json.loads(path.read_text());rs=j['rows'];actual=j['recorded_window']
    issued=[r for r in rs if r['gate']=='pass' and r['v'] is not None]
    assert all(r['checked'] and (r['cap'] is None or r['cap']>.001 or (r['v']==0 and r['w']==0)) for r in issued)
    projected = {r['time']:r for r in rs}
    def isolated(labels):
        return sum(labels[i-1:i+2]==['move','brake','move'] for i in range(1,len(labels)-1))
    actual_labels=['brake' if r['state']=='braking_for_new_obstacle_scan' else
                   'move' if r['state']=='command_delivered' else 'reject' for r in actual]
    labels=actual_labels.copy()
    for i,r in enumerate(actual):
        if r['t'] in projected:
            checked=projected[r['t']]
            labels[i]=('reject' if checked['gate']!='pass' else 'brake' if checked['retry_brake'] else 'move')
    templates=[(r['time'],r['template']) for r in issued
               if r['selection']=='obstruction_arc' and not r['retry_brake'] and r['template'] in (1,2,3,4,5,6)]
    switches=sum((a%2)==(b%2) and (a>=5)!=(b>=5) and t2-t1<.225
                 for (t1,a),(t2,b) in zip(templates,templates[1:]))
    return dict(adjacent_same_side_wide_switches=switches,isolated_actual=isolated(actual_labels),isolated_replay=isolated(labels),search_frames=len(rs),actual_window_frames=len(actual),actual_retry=sum(r['state']=='braking_for_new_obstacle_scan' for r in actual),
        actual_arc=indicators([(r['t'],r['v'],r['w']) for r in actual if r['state']=='command_delivered' and r['selection']=='obstruction_arc']),
        actual_moving_obstruction=indicators([(r['t'],r['v'],r['w']) for r in actual if r['state']=='command_delivered' and r['selection'] in ('obstruction_retreat','obstruction_arc','obstruction_yield')]),
        replay_arc=indicators([(r['time'],r['v'],r['w']) for r in issued if r['selection']=='obstruction_arc' and not r['retry_brake']]),
        retry_delivered=sum(r['retry_brake'] for r in issued), retry_requested=sum(r['retry_brake'] for r in rs),
        strict_geometry_rejects=sum(r['checked'] is False for r in rs),
        admitted=len(issued),unchecked_delivered=sum(not r['checked'] for r in issued),above_ttc=sum(r['boosted'] for r in issued),
        checked_retreat=sum(r['selection']=='obstruction_retreat' and not r['retry_brake'] for r in issued),
        checked_yield=sum(r['selection']=='obstruction_yield' and not r['retry_brake'] for r in issued),
        gates=dict(Counter(r['gate'] for r in rs)))
def scene(path):
    res=json.loads((path/'result.json').read_text());appear=json.loads((path/'obstacle_appearance.json').read_text())
    deploy=json.loads((path/'whole_body_mppi_executed.json').read_text())['checked']
    marks={Path(k).name:v for k,v in deploy.items()}
    rows=list(csv.DictReader((path/'state.csv').open()))
    boundary=appear['actor']['center'][0]+.5*appear['actor']['size'][0]+.40
    passed=next((float(r['t'])+res['start_time_s'] for r in rows if float(r['x'])>=boundary),None)
    # state.csv t starts at trial-start; the appearance event uses plant-relative clock.
    events=[json.loads(l) for l in (path/'control_events.jsonl').open()]
    arrival=next((x['ros_time'] for x in events if x['kind']=='planner_finish' and x['data']),None)
    modes=Counter();evals=0
    for e in events:
        if e['kind']!='mppi_full':continue
        d=e['data'];search=d.get('base_obstruction_search') or {}
        if search.get('retreat_from_tight_stop'):modes['tight_stop']+=1
        if search.get('measured_crossing_approach'):modes['observed_crossing']+=1
        evals+=int(search.get('cruise_external_gap_m') is not None)
    return dict(path=str(path.relative_to(ws)),base_speedup_checks_selected=evals,space_management=dict(modes),
                goal=res['goal_reached'],collision=res['collision_physical'],goal_error_m=res['goal_position_error_m'],
                min_physical_gap_m=min(float(r['external_gap_m']) for r in rows),full_n=len(rows),
                obstacle_appearance_s=appear['t'],pass_x_m=boundary,pass_elapsed_s=None if passed is None else passed-appear['t'],
                planner_finish_ros_s=arrival,final_x=float(rows[-1]['x']),kernel_sha=marks['active_arm_mppi.py'],node_sha=marks['whole_body_mppi.py'])
def main():
    summary={}
    for g in (2,8):
        for history in ('recorded','shadow'):
            for mode in ('before','after'):
                f=out/f'goal{g}_{mode}_{history}.json'
                if f.is_file():summary[f.stem]=replay(f)
    dump(summary,out/'replay_summary.json')
    closed={}
    for p in sorted(out.iterdir()):
        if p.is_dir() and (p/'result.json').exists():closed[p.name]=scene(p)
    for name in ('checked_center','checked_center_repeat','checked_crossing','checked_side'):
        path=ws/'outputs/native_rejoin_20261130'/name;closed['parent_'+name]=scene(path)
    dump(closed,out/'closed_loops.json')
if __name__=='__main__':main()

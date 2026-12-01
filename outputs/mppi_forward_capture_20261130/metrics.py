"""Count every plant pose and MPPI status in the last ten seconds of each trial."""
import csv, hashlib, json, math
from collections import Counter
from pathlib import Path
out=Path(__file__).resolve().parent
ws=out.parents[1]
old=ws/'outputs/mppi_arc_cruise_20261130'
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def one(p):
    r=json.loads((p/'result.json').read_text())
    rows=list(csv.DictReader((p/'state.csv').open()))
    ev=[json.loads(l) for l in (p/'control_events.jsonl').open()]
    full=[(e['ros_time'],e['data']) for e in ev if e['kind']=='mppi_full']
    end=1000+r['simulated_s']
    def category(d):return d['state']+' / '+str(d.get('selection') or d.get('mode') or '—')
    last=dict(Counter(category(d) for t,d in full if end-10<=t<=end))
    def yaw(r):return math.degrees(math.remainder(float(r['yaw']),2*math.pi))
    peak=max(rows,key=lambda row:abs(yaw(row)))
    peak_t=float(peak['t'])+1000+r['start_time_s']
    active=next((d for t,d in reversed(full) if t<=peak_t),{})
    dep=json.loads((p/'whole_body_mppi_executed.json').read_text())['checked']
    actual={k:v for k,v in dep.items() if Path(k).name in ('native_reference_adapter.py','active_arm_mppi.py')}
    hashes_match=all(hashlib.sha256((ws/'src/mm_remani/scripts/mppi'/Path(k).name).read_bytes()).hexdigest()==v for k,v in actual.items()) and len(actual)==2
    return dict(path=str(p.relative_to(ws)),goal=r['goal_reached'],collision=r['collision_physical'],goal_error_m=r['goal_position_error_m'],
        last_xy_m=[float(rows[-1][k]) for k in ('x','y')],last_yaw_deg=yaw(rows[-1]),max_abs_yaw_deg=abs(yaw(peak)),peak_s=float(peak['t']),peak_xy=[float(peak[k]) for k in ('x','y')],peak_last_status=category(active) if active else None,
        poses=len(rows),min_external_gap_m=min(float(s['external_gap_m']) for s in rows),last_10s=last,whole_trial=dict(Counter(category(d) for _,d in full)),verified_hashes=actual,equals_delivery_source=hashes_match)
summary={}
for root,tag,names in [(old,'parent',['delivery_center','repeat_delivery_center','delivery_side','delivery_crossing']),(out,'candidate',['trial_center','verified_center','repeat_center','verified_side','verified_crossing']),(out,'intermediate',['delivery_center','repeat_delivery_center','delivery_side','delivery_crossing']),(out,'release',['final_center','final_repeat_center','final_side','final_crossing'])]:
    for name in names:
        p=root/name
        if (p/'result.json').exists():summary[f'{tag}/{name}']=one(p)
dump(out/'closed_loops.json',summary)
context={'__file__':str(old/'measure.py')}
exec((old/'measure.py').read_text().split('def scene(')[0],context)
paired={}
for g in (2,8):
    for h in ('recorded','shadow'):
        for v in ('before','after'):
            paired[f'{g}_{v}_{h}']=context['replay'](out/f'goal{g}_{v}_{h}.json')
dump(out/'fixed_replay_metrics.json',paired)
for k,s in summary.items():print(k,s['goal'],round(s['goal_error_m'],3),round(s['max_abs_yaw_deg'],1),s['last_10s'])

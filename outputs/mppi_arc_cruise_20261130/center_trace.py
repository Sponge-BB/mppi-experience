"""Summarize each completed final center run including downstream reference handling."""
from pathlib import Path
from collections import Counter
import csv,json
out=Path(__file__).resolve().parent
cases={}
for name in ('delivery_center','repeat_delivery_center'):
    p=out/name
    if not (p/'result.json').exists():continue
    rr=json.loads((p/'result.json').read_text())
    state=list(csv.DictReader((p/'state.csv').open()))
    def interval(labels):
        return {f'{a} / {b}':n for (a,b),n in Counter(labels).most_common()}
    events=[e for e in map(json.loads,(p/'control_events.jsonl').open()) if e['kind']=='mppi_full']
    end=events[-1]['ros_time'];late=[e['data'] for e in events if e['ros_time']>=end-10]
    cases[name]=dict(goal=rr['goal_reached'],collision=rr['collision_physical'],goal_error_m=rr['goal_position_error_m'],
        last_xy=[float(state[-1][c]) for c in ('x','y')],max_x=max(float(s['x']) for s in state),
        last_ten_seconds_status=interval((r['state'],r.get('selection',r.get('mode'))) for r in late),
        last_ten_seconds_above_ttc=sum(r.get('base_v') is not None and r.get('base_safety_speed_limit') is not None and
            abs(r['base_v'])>r['base_safety_speed_limit']+1e-6 for r in late),
        last_ten_seconds_selected_cruise=sum('cruise_external_gap_m' in (r.get('base_obstruction_search') or {}) for r in late))
(out/'center_trace.json').write_text(json.dumps(cases,indent=2)+'\n')

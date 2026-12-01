"""Aggregate finished reruns against the immutable previous recordings."""
import csv,json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from measure import measure

root=Path(__file__).resolve().parents[1]
past=root.parent/'rviz_five_20261201/runs'
rows=[]
for p in [past/name for name in ('crossing','static','combined_encounter')]+sorted((root/'runs').iterdir()):
    if not (p/'result.json').exists() or not (p/'session.json').exists():continue
    with redirect_stdout(StringIO()):
        d=measure(p,save=p.parent==root/'runs')
    rows.append(dict(trial=p.name,scene=d['scene'],finish_s=round(d['finish'][0],2) if d['finish'] else '',
       events=d['all_requested_events'],goal=d['goal'],held=d['held'],collision=d['collision'],gap_cm=round(d['gap']*100,2),
       max_yaw_deg=d['yaw_abs'],max_lateral_m=round(max(abs(d['min_y']),abs(d['max_y'])),3),
       path_m=round(d['length'],3),error_cm=round(d['error_m']*100,2),cancel_frames=d['cancels']))
with (root/'comparison.csv').open('w') as out:
    w=csv.DictWriter(out,fieldnames=rows[0]); w.writeheader();w.writerows(rows)
for r in rows: print(r)

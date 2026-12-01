"""Read the measured state, planner publications and one authoritative console log."""
from pathlib import Path
from types import SimpleNamespace
import re
import json
import sys

import numpy as np
import yaml
sys.path.insert(0, 'src/mm_remani/scripts')
from mppi.native_reference import reference_polynomial


def main():
    p = Path(sys.argv[1])
    result = json.loads((p/'result.json').read_text())
    origin = 1000 + result['start_time_s']
    choices = [p/'launch.log', *p.glob('roslog/*/rosout.log')]
    records = []
    ansi = re.compile(r'\x1b\[[0-9;]*m')
    for log in choices:
        lines = ansi.sub('', log.read_text(errors='replace')).splitlines()
        relevant = [s for s in lines if '[FSM][DetourRejoin]' in s]
        records.append((relevant, log))
    logs, source = max(records, key=lambda item: len(item[0]))
    ref = []
    progress = []
    with (p/'control_events.jsonl').open() as events:
        for e in map(json.loads, events):
            if e['kind'] == 'controller_progress' and e['data'][0]:
                progress.append((e['ros_time'],int(round(e['data'][0]*1e9))))
            if e['kind'] != 'native_trajectory':
                continue
            raw = e['data']
            d = yaml.safe_load(raw) if isinstance(raw, str) else raw
            if not d['trajectory']:
                continue
            msg = SimpleNamespace(singul=d['singul'],trajectory=[SimpleNamespace(**s) for s in d['trajectory']])
            trajectory = reference_polynomial(msg,step=.04)[:,1:3]
            length = float(np.linalg.norm(np.diff(trajectory,axis=0),axis=1).sum())
            stamp = d['header']['stamp']
            ns = stamp['secs'] * 1000000000 + stamp['nsecs']
            ref.append({'elapsed_s':round(e['ros_time'] - origin,5),'reference_stamp_ns':ns,'segment_id':d['trajectory_id'],
                        'length_xy_m':length, 'lateral_extent_m':float(np.max(np.abs(trajectory[:,1]))),
                        'turn_signs':d['singul']})
    for row in ref:
        stamp = row['reference_stamp_ns']
        matching = [when for when, ns in progress if abs(ns - stamp)<=1]
        row['first_matching_controller_progress_s'] = round(min(matching)-origin,5) if matching else None
    validations = dict(log_source=str(source.relative_to(p)),watch_count=sum('Watching' in s for s in logs),
                       accepted_count=sum(bool(re.search(r'accepted=1\b',s)) for s in logs),
                       rejected_count=sum(bool(re.search(r'accepted=0\b',s)) for s in logs),
                       branch_events=logs, published_references=ref)
    (p/'shortcut_audit.json').write_text(json.dumps(validations,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(validations,ensure_ascii=False))
if __name__=='__main__':
    main()

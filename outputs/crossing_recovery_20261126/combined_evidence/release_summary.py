from pathlib import Path
import json
from compare_trials import read_json,trial
out=Path('/home/h/remani_ws/outputs/crossing_recovery_20261126')
runs={name:trial(out,name,parked=name=='stopped_combined') for name in ['baseline','combined_A','combined_B','stopped_combined']}
for name in ('combined_A','combined_B'):
    measured=read_json(out/name/'shortcut_audit.json')
    runs[name]['rejoin']={k:measured[k] for k in ('watch_count','accepted_count','rejected_count','branch_events','published_references')}
head=read_json(out/'headon_combined/result.json')
assert head['completed']
runs['headon_combined']={k:head[k] for k in ('goal_reached','collision_physical','base_path_length_m','min_base_box_gap_m','min_arm_box_gap_m')}
runs['scope']='Robot geometry, motion and obstacles simulated. Source times aligned to the start of each measured trial. A/B use the original crossing fixture. The stopped control clamps the obstacle position at the centerline throughout. The head-on control is a separate unchanged fixture.'
payload=dict(method=runs.pop('scope'), trials=runs)
(out/'comparison.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n')

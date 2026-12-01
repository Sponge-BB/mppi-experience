from pathlib import Path
from types import SimpleNamespace
import numpy as np
import yaml,json,csv,sys,re
sys.path.insert(0,str(Path('src/mm_remani/scripts/mppi').resolve()))
from native_reference import reference_polynomial
root=Path('outputs/real_turn_20261130')
baseline=Path('outputs/moving_prefix_20261130')
def audit(folder):
 d=np.genfromtxt(folder/'state.csv',delimiter=',',names=True)
 r=json.loads((folder/'result.json').read_text())
 origin=1000+r['start_time_s']; routes={};command=[]; scene=[]
 for line in (folder/'control_events.jsonl').open():
  event=json.loads(line);kind=event['kind'];data=event['data'];t=event['ros_time']
  if kind=='native_trajectory':
   if isinstance(data,str):data=yaml.safe_load(data)
   if data['action']!=1:continue
   stamp=data['header']['stamp']; key=stamp['secs']+stamp['nsecs']/1e9
   if data['trajectory_id']==1:
    m=SimpleNamespace(trajectory=[SimpleNamespace(**s) for s in data['trajectory']],singul=data['singul'])
    row=reference_polynomial(m)[0];idx=np.abs(d['t']+origin-key).argmin()
    yaw=float(np.rad2deg(row[3]));body=float(np.rad2deg(d['yaw'][idx])); delta=(yaw-body+180)%360-180
    routes[round(key,6)]=dict(stamp=key,first_gear=data['singul'],planned_yaw_deg=round(yaw,2),base_yaw_deg=round(body,2),start_delta_deg=round(delta,2))
  elif kind=='mppi_full' and data.get('state')=='command_delivered':
   command.append((t,data['mode'],data['reference_source'],data.get('source_stamp'),data.get('native_phase')))
 commands=sorted(command,key=lambda x:x[0])
 indices=np.flatnonzero(abs(d['yaw'])>np.pi/2)
 first=None
 if len(indices):
  i=indices[0];t=origin+d['t'][i];s=max((x for x in commands if x[0]<=t),key=lambda x:x[0])
  first=dict(t_plant=round(d['t'][i],3),command_age=round(t-s[0],3),mode=s[1],source=s[2],native_s=s[4],reference=routes.get(round(s[3],6)))
 log=(folder/'roslog/latest/rosout.log').read_text()
 return dict(trial=folder.name,goal=r['goal_reached'],collision=r['collision_physical'],max_abs_yaw_deg=round(float(np.rad2deg(np.max(abs(d['yaw'])))),1),min_gap_m=round(float(min(d['external_gap_m'])),3),goal_error_m=round(r['goal_position_error_m'],3),guard_events=log.count('Reject discontinuous start gear'),first_above_90=first,references=list(routes.values()))
sets={'before':[p for p in sorted(baseline.iterdir()) if p.name.startswith(('verified','mirrored'))], 'after':[p for p in sorted(root.iterdir()) if p.name.startswith('final_') and (p/'result.json').exists()]}
out={k:[audit(p) for p in paths] for k,paths in sets.items()}
(root/'sim_turns.json').write_text(json.dumps(out,indent=2)+'\n')
for k,rows in out.items():
 for row in rows:print(k,*[row[c] for c in ('trial','goal','collision','max_abs_yaw_deg','min_gap_m','guard_events')], 'start deltas', [r['start_delta_deg'] for r in row['references']])

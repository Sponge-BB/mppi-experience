from pathlib import Path
import json,sys,datetime as dt,collections
import numpy as np
r=Path('experiments/online_remani_validation/results/real_dynamic_20261124-101526/predictor_validation')
ref=json.loads((r.parent/'steering_evidence.json').read_text())['point_cloud']['track']; times=np.array([v['epoch'] for v in ref]);cent=np.array([v['centroid_xy'] for v in ref]);
ts=lambda t: dt.datetime.fromisoformat('2026-11-24T'+t+'+08:00').timestamp()
def sc(name):
 p=json.loads((r/(name+'_sampling.json')).read_text());summary=json.loads((r/(name+'_summary.json')).read_text())
 cmp=json.loads((r/(name+'_direction_match.json')).read_text());windows=cmp['windows']; orig=p['point_frames']
 ans={k:summary[k] for k in ('input_frames','processed_residual_diagnostics','residual_range','over_residual_limit','healthy_messages_true','published_dynamic_frames','nonempty_dynamic_frames')}
 for window in windows:
  start,stop=map(ts,window['clock']); z=[q for q in orig if start-.00001<=q['stamp']<=stop+.00001];n=0;other=0;foreignids=collections.Counter();matched=collections.Counter();first=None
  for q in z:
   expected=np.array([np.interp(q['stamp'],times,cent[:,i]) for i in range(2)])
   if len(q['targets'])==0:continue
   for item in q['targets']:
    dist=np.linalg.norm(np.asarray(item['centroid_xyz'][:2])-expected)
    if dist>.50: other+=1;foreignids[int(item['id'])]+=1
    else: matched[int(item['id'])]+=1
   n+=1
  if window['first_correct_group']:first=window['first_correct_group']['epoch_local']
  result=dict(emits=len(z),nonempty=n,near_observed_cluster_frames=window['matched_within_0_5m'],any_track_within_half_meter_id_counts=dict(matched),other_group_instances=other,other_group_ids=dict(foreignids),direction_comparable=window['independent_lateral_speed_over_0_15_mps_among_matched'],direction_right_agreed=window['direction_agrees_with_projected_velocity_over_0_05_mps'],first_correct=first)
  ans[' / '.join(window['clock'])]=result
 return ans
modes=sys.argv[1:]; modes=modes or ['range3','r3c22','r3c24','r35v12c24','preobserved','bootprior']
out={m:sc(m) for m in modes}
print(json.dumps(out,indent=1))
if len(modes)>1:(r/'candidate_options.json').write_text(json.dumps(dict(notes='Distinct track>0.5m from the independently detected foreground is not necessarily a false positive as there may be other moving things. For planning trial selection also compare tracked velocity direction when the independent foreground is moving. Coordinates and timing as documented in the trial-specific match JSON.',modes=out),indent=2)+'\n')

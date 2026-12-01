from pathlib import Path
import json, collections, datetime as dt,sys
import numpy as np
run=Path('experiments/online_remani_validation/results/real_dynamic_20261124-101526');out=run/'predictor_validation'
mode=sys.argv[1] if len(sys.argv)>1 else 'range3'
j=json.load(open(out/(mode+'_sampling.json')));ref=json.load(open(run/'steering_evidence.json'))
T=np.array([r['epoch'] for r in ref['point_cloud']['track']]);P=np.array([r['centroid_xy'] for r in ref['point_cloud']['track']]);right=np.array(ref['axes']['right_axis_world'])
def fmt(t):return dt.datetime.fromtimestamp(t).strftime('%H:%M:%S.%f')[:-3]
def sec(s):return dt.datetime.fromisoformat('2026-11-24T'+s+'+08:00').timestamp()
records=[]
for r in j['point_frames']:
 t=r['stamp']
 if not (sec('10:20:49.044')-.05<=t<=sec('10:21:08.044')+.05) or t<T[0] or t>T[-1]:continue
 pref=np.array([np.interp(t,T,P[:,c]) for c in range(2)])
 vel=(np.array([np.interp(t+.5,T,P[:,c]) for c in range(2)])-np.array([np.interp(t-.5,T,P[:,c]) for c in range(2)]))
 targets=r['targets']
 distances=[np.linalg.norm(np.array(z['centroid_xyz'][:2])-pref) for z in targets]
 entry=dict(s=t,epoch_local=fmt(t),closest_group=None,observed_fg_lateral_mps=float(vel@right),target_count=len(targets))
 if targets:
  i=int(np.argmin(distances));v=targets[i]; entry.update(min_dist_m=float(distances[i]))
  if distances[i]<=.50:
   value=np.asarray(v['velocity'][:2])
   entry.update(closest_group=v['id'],tracker_xy=v['centroid_xyz'][:2],tracker_lateral_mps=float(value@right),vel_xy=value.tolist(),speed=float(np.linalg.norm(value)),matched_confidence=v['confidence'])
 records.append(entry)
def summary(a,b):
 p=[r for r in records if sec(a)<=r['s']<=sec(b)]
 matched=[r for r in p if r['closest_group'] is not None]; mv=[r for r in matched if abs(r['observed_fg_lateral_mps'])>.15];good=[r for r in mv if np.sign(r['observed_fg_lateral_mps'])*r['tracker_lateral_mps']>.05]
 return {'clock':[a,b],'expected_scan_count_at_10Hz':round((sec(b)-sec(a))*10),'tracker_emits_any_dynamic_frame':len(p),'matched_within_0_5m':len(matched),'independent_lateral_speed_over_0_15_mps_among_matched':len(mv),'direction_agrees_with_projected_velocity_over_0_05_mps':len(good),'first_correct_group':good[0] if good else None,'all_matched_ids':dict(collections.Counter([r['closest_group'] for r in matched])),'rightward_tracker_speed_median_if_marked':float(np.median([r['tracker_lateral_mps'] for r in mv])) if mv else None,'first_qualified':next((q for q in matched if q['speed']>.1),None)}
ranges=[('10:20:49.000','10:20:51.156'),('10:20:49.000','10:21:08.044'),('10:21:02.044','10:21:07.044')]
ans={'reference':'Independent foreground cloud cluster centroid from earlier analysis; matched to closest tracker group centroid within 0.50m. Approximate observable proxy, not labelled pedestrian ground truth. Reference velocity from centroid at t+/-0.5 s, lateral axis fixed to heading at first robot arc. Zero velocity counts as not predicting direction.', 'windows':[summary(a,b) for a,b in ranges], 'rows':records}
(out/(mode+'_direction_match.json')).write_text(json.dumps(ans,indent=2)+'\n')
print(json.dumps(ans['windows'],ensure_ascii=False))

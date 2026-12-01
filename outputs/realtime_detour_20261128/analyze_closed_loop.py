"""Offline audit for the recorded cross/hold/reverse closed-loop scene. No ROS master."""
from collections import Counter
from pathlib import Path
import argparse,csv,json,bisect,sys
import numpy as np
import rosbag,yaml
WS=Path.cwd()
sys.path.insert(0,str(WS/'src/mm_remani/scripts'))
from mppi.active_arm_model import PiperArmModel
from dynamic_rviz_scene import box_gaps

def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def q(x):return round(float(x),5)
def qr(x):return None if x is None else q(x)
def first(x):return next(iter(x),None)
def pct(arr,percentile):return q(np.percentile(arr,percentile)) if len(arr) else None
def audit(run,out):
    result=json.loads((run/'result.json').read_text());app=json.loads((run/'obstacle_appearance.json').read_text())
    dt0=result['start_time_s'];visible=rows(run/'sensor_visibility.csv')
    t0=float(visible[0]['stamp_ros_s'])-float(visible[0]['t'])
    start=app['t']
    obstacles=rows(run/'obstacles.csv')
    if not obstacles:raise ValueError('Missing scene geometry')
    def motion(o):
        v=float(o['vy']);return 1 if v>.01 else (-1 if v<-.01 else 0)
    phase_edges=[(float(x['t'])+dt0,motion(x)) for i,x in enumerate(obstacles) if i==0 or motion(x)!=motion(obstacles[i-1])]
    phases=[m for t,m in phase_edges]
    if phases==[1,0,-1,0]:
        names=['crossing','stationary_at_center','reversing','stationary_off_route']
    elif phases==[1,0]:
        names=['crossing','stationary_at_center']
    else:raise ValueError(phase_edges)
    state=rows(run/'state.csv')
    stimes=np.array([float(x['t'])+dt0 for x in state])
    xyz=np.array([[float(s[k]) for k in ('x','y','yaw','v','w')] for s in state])
    status=[]; commands=[]; speed=[];finish=[];tracking=[];ref=[]; motionobs=[]; track_velocities=[]
    with rosbag.Bag(str(run/'planning.bag')) as b:
        for topic,m,t in b.read_messages(['/sim/cmd_vel','/mppi/status','/planning/safety_speed_limit','/planning/finish','/dynamic_points','/tracking_fault','/planning/trajectory']):
            t=t.to_sec()-t0
            if topic=='/sim/cmd_vel':commands.append((t,float(m.linear.x),float(m.angular.z)))
            elif topic=='/mppi/status':status.append((t,json.loads(m.data)))
            elif topic=='/planning/safety_speed_limit':speed.append((t,float(m.data)))
            elif topic=='/planning/finish' and m.data:finish.append(t)
            elif topic=='/tracking_fault':tracking.append((t,m.data))
            elif topic=='/planning/trajectory':ref.append((t,int(m.action)))
            elif topic=='/dynamic_points' and m.width*m.height:
                fields={f.name:f.offset for f in m.fields}
                vy=np.ndarray((m.width*m.height,),dtype='<f4',buffer=m.data,offset=fields['vy'],strides=(m.point_step,))
                motionobs.append((t,float(np.median(vy)),m.width*m.height))
                tracks=np.ndarray((m.width*m.height,),dtype='<u4',buffer=m.data,offset=fields['track_id'],strides=(m.point_step,))
                for track in np.unique(tracks):
                    track_velocities.append((t,int(track),float(np.median(vy[tracks==track]))))
    sf=sorted(t for t,d in status)
    def nearest_status(t,v,w):
        j=bisect.bisect_left(sf,t)
        if not sf:return {}
        neighboring=status[max(0,j-2):min(j+3,len(status))]
        close=[(abs(st-t),d) for st,d in neighboring if abs(st-t)<.08]
        close.sort(key=lambda x:x[0])
        matching=[d for delta,d in close if abs(d.get('base_v',float('inf'))-v)<1e-5 and abs(d.get('base_w',float('inf'))-w)<1e-5]
        return matching[0] if matching else (close[0][1] if close else {})
    end=finish[0] if finish else result['simulated_s']
    limits=[start]+[t for t,m in phase_edges[1:]]+[end]
    first_visible=first(float(x['t']) for x in visible if int(x['actor_visible_points'])>0)
    first_track=first(t for t,_,_ in motionobs if t>=start)
    first_response=first(t for t,d in status if t>=start and d.get('state')=='command_delivered' and d.get('base_obstruction_search'))
    first_obstacle_response=first(t for t,d in status if t>=start and (d.get('state') in ('braking_for_new_obstacle_scan','obstacle_stop_retry_exhausted') or (d.get('state')=='command_delivered' and d.get('base_obstruction_search'))))
    first_arc=first(t for t,d in status if t>=start and d.get('state')=='command_delivered' and d.get('selected_family') in ('left','right'))
    first_turn=first(t for t,v,w in commands if t>=start and abs(w)>.03)
    first_rolling_turn=first(t for t,v,w in commands if t>=start and abs(w)>.03 and v>.02)
    brief={'first_obstacle_brake_or_delivered_search_s':qr(first_obstacle_response),'first_visible_s':qr(first_visible),'first_nonempty_track_s':qr(first_track),'first_delivered_obstruction_search_s':qr(first_response),'first_delivered_named_arc_s':qr(first_arc),'first_issued_yaw_above_0.03_s':qr(first_turn),'first_issued_forward_and_turn_s':qr(first_rolling_turn)}
    actual_turn=first(t for t,pose in zip(stimes,xyz) if t>=start and abs(pose[4])>.03)
    actual_roll=first(t for t,pose in zip(stimes,xyz) if t>=start and pose[3]>.02 and abs(pose[4])>.03)
    brief['first_measured_yaw_above_0.03_s']=qr(actual_turn)
    brief['first_measured_forward_and_turn_s']=qr(actual_roll)
    params=yaml.safe_load((run/'planner_params.yaml').read_text());model=PiperArmModel.from_parameters(params)
    body=model.body_spheres_batch(np.array([[float(s['joint'+str(i)]) for i in range(1,7)] for s in state]),xyz[:,:3])
    by_t={round(float(o['t'])+dt0,6):o for o in obstacles}
    geometry=[];passing=[]
    for i,t in enumerate(stimes):
        o=by_t.get(round(t,6))
        if o is not None:
            a={'center':[float(o[k]) for k in 'xyz'],'size':[float(o['size_'+k]) for k in 'xyz']}
            g=box_gaps(body[i],a);geometry.append((t,float(min(g[:47])),float(min(g[47:]))))
            if t>=limits[1]:
                far_x=a['center'][0]+.5*a['size'][0]
                base_rear=min(sphere[0]-sphere[3] for sphere in body[i,:47])
                passing.append((t,xyz[i,0]>=far_x,base_rear>=far_x))
    stages={}
    for phase,a,b in zip(names,limits,limits[1:]):
        if b<=a:continue
        rows_= [(t,d) for t,d in status if a<=t<b]
        modes=Counter(d['state'] for _,d in rows_)
        dets=[(t,d,d.get('base_obstruction_search') or {}) for t,d in rows_ if d.get('base_obstruction_search')]
        cases=[(t,d,h) for t,d,h in dets if isinstance(h,dict) and h.get('valid')]
        sides=Counter(d['selected_family'] for _,d in rows_ if d.get('state')=='command_delivered' and isinstance(d.get('selected_family'),str) and d['selected_family'] in ('left','right','yield'))
        cs=[(t,v,w) for t,v,w in commands if a<=t<b]
        g=[r for r in geometry if a<=r[0]<b]
        active=xyz[(stimes>=a)&(stimes<b)]
        gap_pairs=[]
        for t,d,h in cases:
            if len(h.get('external_gaps_m',[]))<8:continue
            side=[max((h['external_gaps_m'][i] for i in ids if h['valid'][i]),default=None) for ids in ((1,3,5),(2,4,6))]
            gap_pairs.append((t,*side))
        both=[l-r for t,l,r in gap_pairs if l is not None and r is not None]
        changes=Counter();dv=[];dw=[]; examples=[]
        for i,(t,v,w) in enumerate(commands):
            if i==0 or not a<=t<b:continue
            tprev,pv,pw=commands[i-1]; dv.append(abs(v-pv));dw.append(abs(w-pw))
            info=nearest_status(t,v,w); state_kind=info.get('state','unknown')
            prev_info=nearest_status(tprev,pv,pw)
            if abs(v)<1e-6 and abs(w)<1e-6 and max(abs(pv),abs(pw))>.03:
                last_limit=next((x for st,x in reversed(speed) if st<=t+.005),None)
                klass='explicit_hard_stop' if last_limit==0 else ('yield_or_other_valid_hold' if state_kind=='command_delivered' else ('obstacle_retry_brake' if state_kind in ('braking_for_new_obstacle_scan','obstacle_stop_retry_exhausted') else 'rejected_to_stop'))
                changes[klass]+=1
            if t-tprev<=.35 and pw*w<0 and min(abs(pw),abs(w))>=.12:
                changes['direct_yaw_flip']+=1
                # Actual gear/linear change separates a reverse manoeuvre from return steering.
                typ=('flip_with_reverse' if min(v,pv)<-.02 else 'flip_forward_or_stopped')
                changes[typ]+=1
                examples.append([q(t),q(t-tprev),q(pv),q(pw),q(v),q(w),prev_info.get('selected_family'),info.get('selected_family')])
        envelope=lambda key:dict(count=len(key),max=qr(max(key)) if key else None,p95=pct(key,95))
        motion=(dict(world_delta_x_m=q(active[-1,0]-active[0,0]),world_delta_y_m=q(active[-1,1]-active[0,1]),net_displacement_m=q(np.linalg.norm(active[-1,:2]-active[0,:2])),net_yaw_deg=q(np.degrees(np.unwrap(active[:,2])[-1]-np.unwrap(active[:,2])[0])),median_abs_speed_m_s=q(np.median(abs(active[:,3]))),max_abs_yaw_rate=q(max(abs(active[:,4])))) if len(active) else {})
        stages[phase]=dict(interval_sim_s=[q(a),q(b)],motion=motion,issued_commands=len(cs),zero_translation_turn_commands=sum(abs(v)<.005 and abs(w)>=.1 for _,v,w in cs),issued_reverse_count=sum(v<-.02 for _,v,w in cs),command_transitions=dict(changes),flip_examples=examples,delta_v=envelope(dv),delta_w=envelope(dw),status_counts=dict(modes),deadline_exceeded=sum(n for key,n in modes.items() if 'deadline' in key),cycle_ms_p95=pct([d['cycle_ms'] for _,d in rows_ if 'cycle_ms' in d],95),hard_speed_limit_zero_messages=sum(v==0 for t,v in speed if a<=t<b),recorded_tracking_fault_true=sum(v for t,v in tracking if a<=t<b),reference_cancellations=sum(v==2 for t,v in ref if a<=t<b),delivered_named_choices=dict(sides),base_templates=dict(frames=len(cases),valid=sum(sum(h['valid']) for _,_,h in cases),total=sum(len(h['valid']) for _,_,h in cases),zero_feasible_frames=sum(not any(h['valid']) for _,_,h in cases)),actor_min_base_gap_m=qr(min(r[1] for r in g)) if g else None,actor_min_arm_gap_m=qr(min(r[2] for r in g)) if g else None,symmetric_same_scan_gap_comparison=dict(both_sides_valid=len(both),left_larger_by_5cm=sum(x>.05 for x in both),right_larger_by_5cm=sum(x<-.05 for x in both),within_5cm=sum(abs(x)<=.05 for x in both),median_left_minus_right_m=pct(both,50)))
        if len(active):
            stages[phase]['base_lateral_position_world_y_m']=[q(min(active[:,1])),q(max(active[:,1]))]
            stages[phase]['base_yaw_absolute_travel_deg']=q(np.sum(np.abs(np.diff(np.unwrap(active[:,2]))))*180/np.pi)
        named=[(t,d.get('selected_family'),(d.get('base_obstruction_search') or {}).get('track_id')) for t,d in rows_ if d.get('state')=='command_delivered' and d.get('selected_family') in ('left','right')]
        stages[phase]['side_label_changes']=[{'t':q(t),'from':named[j-1][1],'to':f} for j,(t,f,track) in enumerate(named) if j and named[j-1][1]!=f]
        if phase=='stationary_at_center':
            ids=Counter(track for t,f,track in named if track is not None)
            chosen=ids.most_common(1)[0][0] if ids else 1
            reported=[w for t,i,w in track_velocities if a+.5<=t<b and i==chosen]
            stages[phase]['tracked_actor_vy_after_half_second']={'track_id':chosen,'n':len(reported),'median_abs':pct(abs(np.array(reported)),50),'peak_abs':qr(max(map(abs,reported))) if reported else None,'above_0.1_abs':sum(abs(w)>.1 for w in reported)}
        stages[phase]['delivered_search_actions']=dict(Counter(d.get('selection','unknown') for _,d in rows_ if d.get('state')=='command_delivered' and d.get('base_obstruction_search')))
        stages[phase]['signed_yaw_change_deg_first4s']=q(np.degrees(np.unwrap(xyz[(stimes>=a)&(stimes<min(a+4,b)),2])[-1]-active[0,2])) if len(active) else None
        initial=xyz[(stimes>=a)&(stimes<min(a+4,b)),:2]
        stages[phase]['net_displacement_first4s_m']=q(np.linalg.norm(initial[-1]-initial[0])) if len(initial) else None
    first_reverse_track=first(t for t,vy,_ in motionobs if len(names)==4 and t>=limits[2] and vy<-.1)
    report=dict(run=run.name,completed=result['goal_reached'],formal_finish=bool(finish),finished_s=qr(end),position_error_m=result['goal_position_error_m'],collision=result['collision_physical'],min_full_external_gap_m=result['min_external_gap_m'],min_actor_base_gap_m=result['min_base_box_gap_m'],min_actor_arm_gap_m=result['min_arm_box_gap_m'],appearance_s=q(start),latency_from_appearance_s={k:qr(v-start) if v is not None else None for k,v in brief.items()},first_observations_sim_s=brief,reverse_track_velocity_latency_s=qr(first_reverse_track-limits[2]) if first_reverse_track is not None else None,stages=stages,total_abort_after_appearance=sum(v['deadline_exceeded'] for v in stages.values()),scope='Simulation time. Intervals bounded by first sample of each recorded ground-truth obstacle velocity and formal finish. Issued commands from /sim/cmd_vel. Yaw flips require consecutive nonzero opposite targets >=0.12 rad/s and gap <=0.35s. A steering correction is not a side switch. Best external gaps among valid paired same-batch left/right profiles [1,3,5] vs [2,4,6]; this alone does not measure global path cost. State CSV sampled every ~0.05s, full-run min_actor gaps use 0.005s plant audit. Deadline counts explicitly reported by MPPI. Receipt clock aligned via sensor visibility CSV.')
    report['passage']={'base_center_passed_far_actor_x_sim_s':qr(first(t for t,center,rear in passing if center)), 'base_rear_passed_far_actor_x_sim_s':qr(first(t for t,center,rear in passing if rear)),'continuous_standing_actor':len(names)==2}
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(run.name,report['completed'],report['latency_from_appearance_s'],report['total_abort_after_appearance'],[(p,s['delta_w']['max'],s['deadline_exceeded'],s['command_transitions']) for p,s in stages.items()])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('out',type=Path);a=p.parse_args();audit(a.run,a.out)

from pathlib import Path
import csv,json,math,sys,collections,hashlib
import rosbag
import numpy as np
out=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_text())
def one(p):
    res=read(p/'result.json'); end=1000+res['simulated_s']; start=1000+res['start_time_s']
    rows=list(csv.DictReader((p/'state.csv').open())); stats=collections.Counter(); modes=collections.Counter(); finishes=[]
    with rosbag.Bag(str(p/'planning.bag')) as bag:
        for _,m,t in bag.read_messages(['/planning/finish']):
            if m.data: finishes.append(t.to_sec()-start)
        ref_arm=None
        for _,m,_ in bag.read_messages(['/planning/trajectory']):
            if m.action==1 and m.trajectory:
                piece=m.trajectory[-1]
                c=np.asarray(piece.data).reshape((piece.num_dim,-1),order='F')
                ref_arm=[np.polyval(row,piece.duration) for row in c[2:]]
                break
    goal=read(p/'session.json')['last_scene']['goal']
    log=(p/'roslog/latest/rosout.log').read_text()
    first=None;last_out=None;since=None;worst=-1.;peak_t=None;arm_since=None;max_after_finish=0.;outside_after_finish=0
    for row in rows:
        t,x,y,yaw,v=map(float,(row[k] for k in ('t','x','y','yaw','v')))
        yaw_error=abs(math.remainder(yaw-goal[2],2*math.pi))
        dist=math.hypot(x-goal[0],y-goal[1])
        absolute_yaw=abs(math.degrees(math.remainder(yaw,2*math.pi)))
        if absolute_yaw>worst:worst=absolute_yaw;peak_t=t
        arm_error=max(abs(float(row['joint'+str(i+1)])-q) for i,q in enumerate(ref_arm))
        joint_speed=max(abs(float(row['dq'+str(i)])) for i in range(1,7))
        whole=(dist<.1 and yaw_error<=.15 and abs(v)<.03 and arm_error<=.12 and
               abs(float(row['w']))<=.05 and joint_speed<=.05)
        if whole:
            if arm_since is None:arm_since=t
        else:arm_since=None
        if finishes and t>=finishes[0]:
            max_after_finish=max(max_after_finish,math.degrees(yaw_error))
            outside_after_finish+=int(dist>.1 or yaw_error>.15 or arm_error>.12)
        if dist<.1 and yaw_error<.15 and abs(v)<.03:
            if since is None:since=t
            if first is None and t-since>=.5:first=t
        else:
            since=None
            if first is not None:last_out=t
    for l in (p/'control_events.jsonl').open():
        ev=json.loads(l)
        if ev['kind']=='mppi_full' and end-10<=ev['ros_time']<=end:
            m=ev['data']; modes[m['state']+' / '+str(m.get('mode') or '-')+' / '+str(m.get('reference_source') or '-')]+=1; stats[m['state']+' / '+str(m.get('selection') or m.get('mode') or '-')] += 1
    exe=read(p/'remani_planner_node_executed.json')
    return dict(dir=p.name,elapsed=res['elapsed_s'],goal=goal,latched=res['goal_reached'],first_settled_s=first,
                kept=first is not None and last_out is None and res['goal_reached'],last_departure_s=last_out,
                final_settling_began_s=since,finish_s=finishes,collision=res['collision_physical'],end_xy=[x,y],
                xy_error_m=dist,yaw_error_deg=math.degrees(yaw_error),max_abs_yaw_deg=worst,
                min_gap_m=min(float(r['external_gap_m']) for r in rows),last10=dict(stats),last10_mode_source=dict(modes),peak_yaw_s=peak_t,samples=len(rows),
                timeout_safe=log.count('Timeout accepted iterate passed IsTrajSafe.'),timeout_delivered=log.count('Published validated timeout iterate'),
                gear_fallback=log.count('Moving gear conflict: brake'),forward_seed=log.count('Native single-gear connection'),
                parked_recovery=log.count('Published checked terminal arm approach.')+log.count('Published checked single-gear terminal approach.'),
                end_arm_max_error_rad=arm_error,final_wholebody_hold_began_s=arm_since,
                max_yaw_error_after_finish_deg=max_after_finish if finishes else None,
                poses_outside_after_finish=outside_after_finish if finishes else None,
                qualified=bool(first is not None and last_out is None and finishes and finishes[0]<=120 and
                               arm_since is not None and t-arm_since>=.5 and outside_after_finish==0 and not res['collision_physical']),
                ros_binary=exe['sha256'])
if __name__=='__main__':
    results={}
    for arg in sys.argv[1:]:
        p=Path(arg)
        if (p/'session.json').exists():
            m=one(p);results[p.name]=m;print(p.name,m['kept'],m['finish_s'],m['xy_error_m'],m['max_abs_yaw_deg'],m['timeout_delivered'])
    (out/'closed_loops.json').write_text(json.dumps(results,indent=2)+'\n')

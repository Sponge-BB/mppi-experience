"""Isolate the failed fallback from a recorded pose. Sensor sequence is fixed, base feedback is integrated."""
import runpy
from pathlib import Path
from collections import Counter, deque
import csv, json, math
import numpy as np
import rosbag
from dataclasses import replace
p=Path(__file__).resolve().parent
context=runpy.run_path(str(p/'center_probe.py'))
case=context['case'];kernel=context['kernel'];adapter=context['adapter']
Snapshot=context['Snapshot'];first_check=context['checked_first_step'];base_command=context['base_command']
rows=[]
for l in (case/'control_events.jsonl').open():
    e=json.loads(l)
    if e['kind']!='mppi_full' or not 1062.49<=e['ros_time']<1110:continue
    d=e['data']; diag=d['candidate_diagnostics']
    if 'capture_inputs' not in diag:continue
    c=diag['capture_inputs']; end=diag.get('checked_inputs')
    rows.append((c,end,d))
rows=deque(rows)
s=context['feedback'](rows[0][0]);initial_state=s.copy()
phase=rows[0][2]['native_phase'];sl=0.;gear=adapter.native.gears[0]
base=adapter._base_samples(phase,sl,s[2],0);arm=adapter._arm_samples(np.full(kernel.H,phase))
path=adapter.native.refs[0];heading=path[np.isfinite(path[:,2]),2][-1]
kernel.last_published_base=None;kernel.previous=None
series=[];obs=None;buf={};prev=None;settled=0.
with rosbag.Bag(str(case/'planning.bag')) as bag:
    for _,msg,_ in bag.read_messages(['/mppi/collision_snapshot']):
        a=np.asarray(msg.data)
        if obs is None and not a[20]:continue
        obs=Snapshot.decode(a,obs)
        seq=int(a[2]);buf[seq]=obs
        if seq-15 in buf:del buf[seq-15]
        while rows and int((rows[0][1] or rows[0][0])['snapshot_header'][2])<=seq:
            c,l,d=rows.popleft()
            now=c['checked_at']
            if prev is not None:
                delta=now-prev[0]
                n=max(1,math.ceil(delta/.05))
                for _ in range(n):s=kernel.advance(s[None],prev[1][None],delta/n)[0]
            cap=d.get('base_safety_speed_limit')
            snap=replace(buf[int(c['snapshot_header'][2])],hold_obstacle_endpoint_in_preview=True)
            targets=adapter.forward_capture_targets(s,0,phase,sl,base[0])
            if targets is None:raise ValueError('lost spatial capture at frozen phase')
            ctx=dict(base_samples=base,identity=(adapter.native.start,0),gear=gear,resume_distance=adapter.resume_distance,yaw_hold_speed=adapter.yaw_hold_speed,base_speed_limit=cap,forward_capture_targets=targets,forward_capture_endpoint=(*path[-1,:2],heading))
            res,info=kernel.plan(s,base[:,:4],arm,snap,now,ctx)
            cmd=np.zeros(8);gate='brake_no_original_delivery_state'
            if l is not None and res is not None:
                cand=res[0][0].copy();cand[:2]=base_command(cand,kernel.limits)
                if cap is not None:
                    if cap<=.001:cand[:2]=0.
                    else:cand[0]=np.clip(cand[0],-cap,cap)
                strict=buf[int(l['snapshot_header'][2])]
                try:
                    if not strict.fresh(l['checked_at']):raise ValueError('stale')
                    first_check(kernel,s,cand,strict,l['checked_at'])
                    cmd=cand; gate='pass'
                except ValueError as exc:gate=str(exc)
            elif res is None:gate='no_valid_plan'
            v,w=cmd[:2];kernel.last_published_base=(now,(v,w))
            error=np.linalg.norm(path[-1,:2]-s[:2])
            if error<.10 and abs(s[2])<.15 and abs(s[3])<.03:settled+=(now-prev[0] if prev else 0.)
            else:settled=0.
            series.append((now,*s[:3],v,w,error,gate,info.get('selection')))
            prev=now,cmd
            if settled>.5:break
        if settled>.5 or not rows:break
with (p/'checkpoint.csv').open('w') as f:
    wr=csv.writer(f);wr.writerow(['t','x','y','yaw','v','w','goal_error_m','gate','selection']);wr.writerows(series)
result=dict(note='固定旧仿真的传感器和时钟序列，从故障帧积分新底盘反馈，只运行丢失交接后的同挡位捕获；不是重新渲染传感器的整套ROS闭环。',initial=initial_state[:3].tolist(),phase=phase,
    steps=len(series),duration_s=series[-1][0]-series[0][0],settled=settled>.5,final=series[-1][1:4],goal_error_m=series[-1][6],
    peak_abs_yaw_deg=max(abs(math.degrees(r[3])) for r in series),gate=dict(Counter(r[7] for r in series)))
(p/'checkpoint.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(result)

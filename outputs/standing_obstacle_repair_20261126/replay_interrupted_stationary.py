"""Replay old and new checks on the actually observed pause after a velocity spike."""
from dataclasses import replace
from pathlib import Path
import json
import sys
import numpy as np
import rosbag
from replay_stationary_margin import OUT, wire, Snapshot, PiperArmModel, WS
sys.path.insert(0,str(WS/'src/mm_remani/scripts/mppi'))
from active_arm_mppi import WholeBodyMPPI

def check(folder,lo,hi):
    params=json.loads((folder/'runtime_vehicle_params.json').read_text())
    cfg=params['whole_body_mppi'];model=PiperArmModel.from_parameters(params['remani_planner_node'])
    model.lower[5], model.upper[5]=max(-.35,model.lower[5]),min(.35,model.upper[5])
    kernel=WholeBodyMPPI(model,cfg['base_limits'],(model.lower,model.upper,cfg['arm_velocity'],cfg['arm_acceleration']),
        cfg['postures'],horizon=cfg['horizon'],step=1./cfg['rate_hz'],random_samples=cfg['random_samples'],arm_position_servo=cfg['arm_position_servo'])
    decisions={}
    for e in map(json.loads,(folder/'control_events.jsonl').open()):
        if e['kind']=='mppi_full' and lo < e['ros_time'] < hi:
            d=e['data']['candidate_diagnostics']
            if 'snapshot_header' in d and e['data']['state']=='braking_for_new_obstacle_scan':
                decisions[int(d['snapshot_header'][2])]=d
    assert decisions
    prev=None;rows=[]
    with rosbag.Bag(str(folder/'planning.bag')) as bag:
        for _,raw,t in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
            if t.to_sec()>hi:break
            a=wire(raw)
            if prev is None and not a[20]:continue
            prev=Snapshot.decode(a,prev);seq=int(a[2])
            if seq not in decisions:continue
            d=decisions[seq]
            assert np.array_equal(prev.header,d['snapshot_header'])
            snap=replace(prev,hold_obstacle_endpoint_in_preview=True)
            old=replace(snap,stationary_since={})  # The pre-repair dwell had expired in all these initial retry cycles.
            x=np.array(d['measured_state']);r=np.array(d['native_base_samples']);arm=np.array(d['native_arm_reference'])
            track=dict(identity=d['reference_revision'],gear=d['native_gear'],base_samples=r,
                resume_distance=d['native_base_resume_distance'],yaw_hold_speed=d['native_yaw_hold_speed'])
            controls,labels=kernel.proposals(x,r[:,:4],arm,tracking=track)
            if 'structured_labels' in d:
                assert list(map(list,labels))==d['structured_labels'][:len(labels)]
            zero=np.zeros((1,kernel.H,8))
            search=d.get('base_obstruction_search',{});inner=search.get('base_obstruction_search',search)
            logged=inner.get('external_gaps_m',[None])[-1]
            entry=dict(seq=seq,t=d['plan_time'],source=a[18],
                       tracks=[dict(id=int(i),speed=float(np.linalg.norm(v)),dwell=float(a[18]-prev.stationary_since[i][0]) if i in prev.stationary_since else None,return_evidence=i in prev.stationary_interruptions)
                               for i,(v,tree) in zip(prev.track_ids,prev.groups)],recorded_stop=logged)
            for name,ss in [('before',old),('after',snap)]:
                _,valid,_,_=kernel.evaluate(x,controls,r[:,:4],arm,ss,d['plan_time'],tracking=track)
                if name=='before' and 'structured_labels' in d:
                    err=np.max(np.abs(np.array(d['structured_external_gaps'][:len(labels)])-kernel.last_external_gaps))
                    assert err < .01,(seq,err)
                _,_,_,_=kernel.evaluate(x,zero,r[:,:4],arm,ss,d['plan_time'],tracking=track)
                if name=='before' and logged is not None:
                    assert abs(kernel.last_external_gaps[0]-logged)<.02,(seq,kernel.last_external_gaps[0],logged)
                entry[name]=dict(proposals=len(valid),valid=int(valid.sum()),valid_indices=np.flatnonzero(valid).tolist(),stop_m=float(kernel.last_external_gaps[0]))
            print(folder.name,entry)
            rows.append(entry)
    return rows

if __name__=='__main__':
    results={name:check(OUT/name,lo,hi) for name,lo,hi in [('center_wide',1032.6,1033.19),('side_wide',1018.8,1019.4)]}
    (OUT/'interrupted_stationary_replay.json').write_text(json.dumps(results,indent=2)+'\n')

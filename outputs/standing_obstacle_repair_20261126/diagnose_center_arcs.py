"""Compare measured dynamic point constraints on the six centre-stop proposals.
The first trial did not record its ESDF. Rejects reproduced using only measured
points suffice to rule out a candidate; a positive gap omits the static ESDF.
"""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial import cKDTree
import rosbag
from sensor_msgs.point_cloud2 import read_points

OUT=Path(__file__).resolve().parent
WS=OUT.parents[1]
sys.path.insert(0, str(WS/'src/mm_remani/scripts/mppi'))
from active_arm_model import PiperArmModel
from active_arm_mppi import WholeBodyMPPI
from native_reference_adapter import NativeReferenceAdapter

def audit(folder):
    params=json.loads((folder/'runtime_vehicle_params.json').read_text())
    cfg=params['whole_body_mppi']
    model=PiperArmModel.from_parameters(params['remani_planner_node'])
    model.lower[5],model.upper[5]=max(-.35,model.lower[5]),min(.35,model.upper[5])
    k=WholeBodyMPPI(model,cfg['base_limits'],(model.lower,model.upper,cfg['arm_velocity'],cfg['arm_acceleration']),
        cfg['postures'],horizon=cfg['horizon'],step=1./cfg['rate_hz'],random_samples=cfg['random_samples'],arm_position_servo=cfg['arm_position_servo'])
    adapter=NativeReferenceAdapter(k,k)
    scans={}; speeds=[]; traj=[]
    with rosbag.Bag(str(folder/'planning.bag')) as bag:
        for topic,msg,stamp in bag.read_messages(['/planning/trajectory','/dynamic_points','/planning/safety_speed_limit']):
            if topic.endswith('trajectory'):traj.append((stamp.to_sec(),msg))
            elif topic.endswith('limit'):speeds.append((stamp.to_sec(),msg.data))
            else:scans[msg.header.stamp.to_nsec()]=msg
    rows=[]
    for ev in map(json.loads,(folder/'control_events.jsonl').open()):
        if ev['kind']!='mppi_full' or not 1047.<ev['ros_time']<1057.:continue
        d=ev['data']['candidate_diagnostics']; search=d.get('base_obstruction_search')
        if not search or 'measured_state' not in d:continue
        stamp=d['plan_time']; x=np.array(d['measured_state']);r=np.array(d['native_base_samples']);arm=np.array(d['native_arm_reference'])
        h=np.array(d['snapshot_header']);scan=scans[round(1e9*h[18])]
        names=['x','y','z','vx','vy','vz','confidence','track_id']
        for f in list(names):
            if f not in [m.name for m in scan.fields]:names.remove(f)
        points=np.array(list(read_points(scan,field_names=names)))
        assert np.all(points[:,3:6]==0.) and len(points)==h[13]
        tree=cKDTree(points[:,:3])
        adapter.native.clear()
        for t,msg in traj:
            if t<=stamp:adapter.native.feed(msg,t)
        raw=adapter._base_samples(d['native_phase'],1.,x[2],d['native_gear_block'])
        expected=adapter._base_samples(d['native_phase'],d['native_time_scale'],x[2],d['native_gear_block'])
        np.testing.assert_allclose(expected,r)
        cap=next(v for t,v in reversed(speeds) if t<=stamp)
        tracking=dict(identity=d['reference_revision'],gear=d['native_gear'],base_samples=r,detour_geometry=raw,
                      base_obstruction=search['hit_xy'],base_speed_limit=cap,resume_distance=d['native_base_resume_distance'],
                      yaw_hold_speed=d['native_yaw_hold_speed'])
        if 'local_track_id' in search:tracking['local_track_id']=search['local_track_id']
        class Field:
            header=h
            def query(self,spheres,times):
                self.times=times-stamp
                radii=spheres[...,3].copy()
                radii[:,:47]+=h[11]
                self.unpadded=tree.query(spheres[...,:3])[0]-radii
                delta=np.minimum(h[16],np.maximum(0.,times-h[18]))
                padded=self.unpadded-(h[25]+h[26]*delta+.5*h[27]*delta**2)[:,None]
                self.gaps=padded
                return np.min(padded,axis=-1),180.*np.sum(np.maximum(0.,.08-padded)**3,axis=-1)
        f=Field()
        got={}
        def record(*args,**kwargs):
            got['controls']=args[1].copy()
            return WholeBodyMPPI.evaluate(k,*args,**kwargs)
        k.evaluate=record
        _,info=k.obstruction_arcs(x,r[:,:4],arm,f,stamp,tracking)
        starts=np.flatnonzero(np.isclose(f.times,0.))
        splits=np.split(f.gaps,starts[1:])
        ts=np.split(f.times,starts[1:])
        before=np.split(f.unpadded,starts[1:])
        def describe(g,t,raw):
            i,j=np.unravel_index(np.argmin(g),g.shape)
            bad=np.flatnonzero(g.min(axis=1)<0.)
            return dict(sphere=int(j),group='base' if j<47 else 'arm_link_%d'%(model.link_ids[j-47]+1),
                        gap=float(g[i,j]),raw=float(raw[i,j]),t_min=float(t[i]),first=float(t[bad[0]]) if len(bad) else None)
        replay=info.get('base_obstruction_search',info)
        miss_error=np.abs(np.array(search['projected_miss_m'])-np.array(replay['projected_miss_m']))
        rows.append(dict(t=stamp,speed_limit=cap,first_controls=got['controls'][:,0,:2].tolist(),logged_valid=search['valid'],replay_valid=replay['valid'],miss_error_m=miss_error.tolist(),candidates=[describe(*vals) for vals in zip(splits,ts,before)]))
        if len(rows)==1:
            probe=[]; seq=[]; side=[]; controls=got['controls']
            for sign in [-1,1]:
                for pivot_s in [.6,1.2,1.8,2.1]:
                    for v in [.04,.07,cap]:
                        u=controls[0].copy(); u[:,:2]=0.
                        pivot_n=int(round(pivot_s/k.dt))
                        u[:pivot_n,1]=sign*k.limits['wmax']
                        u[pivot_n:,0]=v
                        seq.append(u); side.append((sign,pivot_s,v))
            _,valid,_,states=WholeBodyMPPI.evaluate(k,x,np.array(seq),r[:,:4],arm,f,stamp,tracking=tracking)
            starts=np.flatnonzero(np.isclose(f.times,0.)); individual=np.split(f.gaps,starts[1:])
            for i,(s,pv,v) in enumerate(side):
                z=states[i,-1]; delta=np.array(search['hit_xy'])-z[:2]
                heading=np.array([np.cos(z[2]),np.sin(z[2])])
                miss=min(np.linalg.norm(delta-max(0.,delta@heading)*heading),min(np.linalg.norm(states[i,:,:2]-search['hit_xy'],axis=1)))
                probe.append(dict(side=s,pivot_s=pv,move_v=v,gap_m=float(np.min(individual[i])),dynamic_pass=bool(valid[i]),
                         forward_m=float(z[0]-x[0]),side_m=float(z[1]-x[1]),miss_m=float(miss)))
            rows[-1]['timing_probes']=probe
            print('best',sorted([v for v in probe if v['dynamic_pass']],key=lambda t:-t['forward_m'])[:6])

    assert rows
    return rows

if __name__=='__main__':
    p=OUT/'center_first'
    (OUT/'center_first_arc_diagnosis.json').write_text(json.dumps(audit(p),indent=2)+'\n')

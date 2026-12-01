"""Read-only replay of deterministic MPPI candidate failures on their original field.

The current reference consists of the exact saved time-indexed base and arm arrays.
Each alternate removes one contribution for diagnosis only. No operating setting
or sensor data is changed, and a geometrically valid row is not proof of a bypass.
"""
from pathlib import Path
from datetime import datetime
from dataclasses import replace
import json
import struct
import sys
import numpy as np
import yaml
import rosbag

HERE=Path(__file__).resolve().parent
TRIAL=HERE.parents[1]
WS=next(p for p in HERE.parents if (p/'devel/setup.bash').is_file())
sys.path.insert(0,str(WS/'src/mm_remani/scripts/mppi'))
from active_arm_mppi import WholeBodyMPPI,Snapshot
from active_arm_model import PiperArmModel

def clock(t):
    return datetime.fromtimestamp(t).astimezone().isoformat(timespec='milliseconds')

def wire(raw):
    data=raw[1];off=4
    for _ in range(struct.unpack_from('<I',data)[0]):
        off+=12+struct.unpack_from('<I',data,off)[0]
    return np.frombuffer(data,'<f8',count=struct.unpack_from('<I',data,off+4)[0],offset=off+8)

class SaturateAtForecast(Snapshot):
    def query(self,spheres,time):
        # The deployed rollout already holds track geometry at H. Clipping
        # query time only changes the subsequent growth of the safety radius.
        return super().query(spheres,np.minimum(time,self.header[18]+self.header[16]))

def main():
    param=yaml.safe_load((TRIAL/'meta/vehicle-feedback-params.yaml').read_text())
    cfg=param['whole_body_mppi']
    planner=param['remani_planner_node']
    model=PiperArmModel.from_parameters(planner)
    model.lower[5]=max(model.lower[5],-.35)
    model.upper[5]=min(model.upper[5],.35)
    ker=WholeBodyMPPI(model,cfg['base_limits'],(model.lower,model.upper,cfg['arm_velocity'],cfg['arm_acceleration']),
        cfg['postures'],horizon=cfg['horizon'],step=1./cfg['rate_hz'],random_samples=cfg['random_samples'])
    decisions={}
    for f in sorted(TRIAL.glob('core_*.bag')):
        with rosbag.Bag(str(f)) as b:
            for _,msg,t in b.read_messages(['/mppi/status']):
                stamp=t.to_sec()
                s=json.loads(msg.data); d=s['candidate_diagnostics']
                hm=clock(stamp)[11:23]
                if not ('19:46:39.800'<hm<'19:46:42.880' or '19:47:37.000'<hm<'19:47:37.800'):continue
                if 'structured_labels' in d and 'native_base_samples' in d:
                    decisions[int(d['snapshot_header'][2])]=(stamp,s)
    snaps={};prev=None
    for f in sorted(TRIAL.glob('geometry_*.bag')):
        with rosbag.Bag(str(f)) as b:
            if not b.get_message_count():continue
            ts=[t for t,_ in decisions.values()]
            if not any(b.get_start_time()-2 < t < b.get_end_time()+2 for t in ts): continue
            for _,raw,t in b.read_messages(['/mppi/collision_snapshot'],raw=True):
                a=wire(raw);h=a[:32]; seq=int(h[2])
                if seq in decisions or h[20]: prev=Snapshot.decode(a,prev)
                if seq in decisions:snaps[seq]=prev
    assert set(decisions)==set(snaps),(set(decisions)-set(snaps))
    rows=[]
    for seq,(stamp,s) in sorted(decisions.items()):
        d=s['candidate_diagnostics']; x=np.array(d['measured_state']);r=np.array(d['native_base_samples'])
        arm=np.array(d['native_arm_reference'])
        tracking={'identity':d['reference_revision'],'gear':d['native_gear'],'base_samples':r,'resume_distance':d['native_base_resume_distance'],'yaw_hold_speed':d['native_yaw_hold_speed']}
        controls,labels=ker.proposals(x,r[:,:4],arm,tracking=tracking)
        n=len(labels)
        assert list(map(list,labels))==d['structured_labels'][:n]
        base_modes = ['nominal', 'reduced_speed', 'stationary', 'steer_right', 'steer_left', 'reverse']
        assert n % len(base_modes) == 0
        field=snaps[seq];assert np.array_equal(field.header,d['snapshot_header'])
        original=replace(field,hold_obstacle_endpoint_in_preview=cfg['hold_obstacle_endpoint_in_preview'])
        constant=original.header.copy();constant[26:28]=0.
        # Equal geometric motions, physical robot, and occupied field across all variants.
        variants={'recorded':original,
                  'without_dynamic_layer':replace(original,groups=[],track_ids=()),
                  'dynamic_positions_without_growth':replace(original,header=constant),
                  'dynamic_growth_only_to_forecast_horizon':SaturateAtForecast(**vars(original))}
        row={'bag_time':clock(stamp),'seq':seq,'recorded_state':s['state'],'total_recorded_feasible':d['feasible'],
             'measured_xy':x[:2].tolist(),'scan_age_s':d['plan_time']-field.header[18],
             'forecast_window_s':field.header[16], 'growth_model_m_mps_mps2':field.header[25:28].tolist(),
             'moving_tracks':[dict(id=id,points=len(tree.data),velocity_mps=v.tolist()) for (v,tree),id in zip(field.groups,field.track_ids)],
             'recorded_structured':len(d['structured_labels']),'replayed_structured':n,'recorded_random':len(d.get('random_valid',[])),'diagnostic_variants':{}}
        for name,sc in variants.items():
            _,valid,_,_=ker.evaluate(x,controls,r[:,:4],arm,sc,d['plan_time'],tracking=tracking)
            gaps=ker.last_external_gaps; details=ker.last_evaluation_diagnostics
            row['diagnostic_variants'][name]={'feasible':int(valid.sum()),'gap_min_max_m':[float(min(gaps)),float(max(gaps))],
                'feasible_indices':np.flatnonzero(valid).tolist(),'external_gaps_m':gaps.tolist(),
                'feasible_base_modes': sorted({base_modes[i % len(base_modes)] for i in np.flatnonzero(valid)}),
                'first_violations_s':details['first_external_violation_s']}
            if name=='recorded':
                original_gaps=d['structured_external_gaps'][:n]
                row['max_abs_gap_error_vs_logged_m']=float(np.max(np.abs(np.array(original_gaps)-gaps)))
                row['same_valid_flags']=list(valid)==d['structured_valid'][:n]
                assert row['same_valid_flags'] and row['max_abs_gap_error_vs_logged_m'] < 1e-3
        rows.append(row)
    r=dict(method='Deterministic non-warm structured controls, matched saved measured state, exact collision snapshot and native timed reference, runtime thresholds and braking. Previous/random sequences excluded. Using node capture time rather than lock-acquisition time may perturb sub-millimetre differences; flag and numeric gap reconstruction given per cycle. Same motion of tracked points in the no-growth variant. Diagnostic alternatives are not safe control proposals.',rows=rows)
    (HERE/'fast_clearance_replay.json').write_text(json.dumps(r,indent=2)+'\n')
    for a in rows:
        print(a['bag_time'],a['max_abs_gap_error_vs_logged_m'],a['same_valid_flags'],*[x['feasible'] for x in a['diagnostic_variants'].values()],a['replayed_structured'],[len(a['moving_tracks'])])
if __name__=='__main__':main()

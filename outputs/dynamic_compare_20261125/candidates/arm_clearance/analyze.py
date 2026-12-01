#!/usr/bin/python3
"""Audit upper-arm clearance intervention, execution, sensor visibility and real snapshot evidence."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path('/home/h/remani_ws')
sys.path.insert(0,str(ROOT/'src/mm_remani/scripts/mppi'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from active_arm_mppi import Snapshot, WholeBodyMPPI
from active_arm_model import PiperArmModel


def analyze(trial):
    result=json.loads((trial/'result.json').read_text())
    params=json.loads((trial/'runtime_vehicle_params.json').read_text())
    info=json.loads((trial/'experiment.json').read_text())
    c=params['whole_body_mppi']
    m=PiperArmModel.from_parameters(params['remani_planner_node'],ROOT/'src/my_description/robot/mm.urdf',
                                    ROOT/'src/mm_remani/config/mppi_shoulder_wrist_proxy.json')
    m.lower[5]=max(m.lower[5],-.35)
    m.upper[5]=min(m.upper[5],.35)
    kernel=WholeBodyMPPI(m,c['base_limits'],(m.lower,m.upper,c['arm_velocity'],c['arm_acceleration']),
                         c['postures'],horizon=c['horizon'],step=1./c['rate_hz'],random_samples=c['random_samples'])
    def csv_rows(name):
        with (trial/name).open() as f:
            return list(csv.DictReader(f))
    state=csv_rows('state.csv')
    times=np.array([float(v['t']) for v in state])
    def at(t):
        row=state[int(np.argmin(abs(times-t)))]; return np.array([float(row[k]) for k in
            ('x','y','yaw','v','w',*[f'joint{i}' for i in range(1,7)],*[f'dq{i}' for i in range(1,7)])])
    earliest=result['appearance_time_s']-result['start_time_s']
    contact=(result['first_violation'] or {}).get('t')
    limit=contact if contact is not None else earliest+10.
    ref_q=np.array(info['initial_arm_rad'])
    initial_arm=m.arm_spheres(ref_q)
    visible=[float(r['stamp_ros_s'])-1000.-result['start_time_s'] for r in csv_rows('sensor_visibility.csv')
             if int(r['actor_visible_points'])>0 and float(r['stamp_ros_s'])-1000.-result['start_time_s']<=limit]
    issued=Counter()
    arm_top=[]
    stops=[]
    move=[]
    horizon_rate=[]
    first={}
    for line in (trial/'control_events.jsonl').open():
        ev=json.loads(line);t=ev['ros_time']-1000.-result['start_time_s']
        if not earliest-.01<=t<=limit+.01 or ev['kind']!='mppi_full':
            continue
        d=ev['data']
        key=d.get('selection',d.get('mode',d.get('state','unknown')))
        issued[key]+=1
        if key not in first:
            first[key]=dict(time_s=t,base_v=d.get('base_v'),family=d.get('selected_family'))
        if d.get('selection')=='overhead_arm_retraction':
            move.append((t,d.get('base_v')))
    for t in times[(times>=earliest)&(times<=limit)][::5]:
        st=at(t); a=m.arm_spheres(st[5:11]); arm_top.append(float(np.max(a[:,2]+a[:,3])))
        if st[3] < .02:
            stops.append(float(t))
    truth=csv_rows('obstacles.csv')
    obs_times=np.array([float(r['t']) for r in truth])
    def true_box(t):
        if not len(obs_times) or min(abs(obs_times-t))>.12:
            return None
        row=truth[int(np.argmin(abs(obs_times-t)))]
        return np.array([float(row[k]) for k in ('x','y','z')]),np.array([float(row[k]) for k in ('size_x','size_y','size_z')])
    initially_seen=[true_box(t) for t in visible if t<=earliest+2.5]
    initially_seen=[row for row in initially_seen if row is not None]
    capture=trial/'overhead_field_capture.json'
    actual_fields=[]
    if capture.is_file():
        for frame in json.loads(capture.read_text())['records']:
            sn=Snapshot.decode(np.load(trial/frame['file'])['wire'])
            t=frame['fusion']-1000.-result['start_time_s']
            st=at(t);v=abs(st[3])
            trajectory=np.tile([st[0],st[1],st[2],v,0,v],(kernel.H+1,1))
            # Reproduce the straight geometric classifier against the real measured field.
            # This is an audit of the spatial trigger; exact planner mode comes from issued messages.
            trajectory[:,:2] += (.2*np.arange(kernel.H+1)*kernel.dt)[:,None]*np.array([np.cos(st[2]),np.sin(st[2])])
            tr=dict(gear=1,base_samples=trajectory)
            seen=kernel.overhead_on_route(st,ref_q,sn,tr)
            region={}
            current=true_box(t)
            if initially_seen:
                # Compare the same real-world ROI with the true obstacle position at each later time.
                # Geometry labels are used only in the report after execution.
                lo=np.min([xyz-size/2 for xyz,size in initially_seen],axis=0)
                hi=np.max([xyz+size/2 for xyz,size in initially_seen],axis=0)
                origin=sn.header[8:11]
                res=sn.header[11]
                ix=[np.flatnonzero((coord>=lo[i])&(coord<=hi[i])) for i,n in enumerate(sn.distance.shape)
                    for coord in [origin[i]+(np.arange(n)+.5)*res]]
                if all(len(ids) for ids in ix):
                    field=sn.distance[np.ix_(*ix)]
                    least=np.array(np.unravel_index(np.argmin(field),field.shape))
                    occupied=np.argwhere(field<=1e-8)
                    world=origin+(np.array([ix[i][least[i]] for i in range(3)])+.5)*res
                    near=None if not len(occupied) else (origin+(np.array([ix[i][occupied[:,i]] for i in range(3)]).T+.5)*res)
                    box_gap=None
                    if near is not None and current is not None:
                        xyz,size=current
                        box_gap=float(np.min(np.linalg.norm(np.maximum(abs(near-xyz)-size/2,0),axis=1)))
                    region=dict(original_visible_bounds=[lo.tolist(),hi.tolist()],samples=int(field.size),
                                min_esdf_m=float(field.min()),zero_or_negative_cells=int(len(occupied)),
                                lowest_cell_xyz=world.tolist(),nearest_current_box_distance_m=box_gap)
            actual_fields.append(dict(t=t,source=frame['file'],base_xy=st[:2].tolist(),measured_v=v,
                upper_box_position_at_frame=None if current is None else current[0].tolist(),
                previously_lidar_visible_box_space=region,
                dynamic_points=int(sn.header[13]),static_geometry_witness=None if seen is None else seen[0].tolist()))
    data=dict(first_appearance_elapsed_s=earliest,first_contact_elapsed_s=contact,evaluation_interval_end_s=limit,
              first_visible_s=min(visible,default=None),last_visible_s=max(visible,default=None),
              visible_frames_before_limit=len(visible),selection_counts_before_limit=dict(issued),
              first_selection=first,protection_deliveries=len(move),first_measured_stop_s=stops[0] if stops else None,
              initial_arm_top_m=float(max(initial_arm[:,2]+initial_arm[:,3])),minimum_measured_arm_top_before_limit_m=min(arm_top,default=None),
              measured_static_geometry_checks=actual_fields,collision_physical=result['collision_physical'],
              goal_reached=result['goal_reached'],final_goal_error_m=result['goal_position_error_m'])
    (trial/'arm_clearance_analysis.json').write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trial',type=Path);a=p.parse_args();analyze(a.trial)

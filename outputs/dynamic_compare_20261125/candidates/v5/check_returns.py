#!/usr/bin/python3
"""Check admission against captured MID360 frames and the same numerical sensor used in the crossing."""
from pathlib import Path
import csv,json,sys
import numpy as np
from tf.transformations import euler_matrix
ROOT=Path('/home/h/remani_ws')
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src/mm_remani/scripts'))
sys.path.insert(0,str(HERE/'scripts/mppi'))
from active_arm_model import PiperArmModel
from active_arm_mppi import WholeBodyMPPI,Snapshot
from overhead_returns import RecentUpperReturns
from dynamic_rviz_scene import sensed_cloud
out=ROOT/'outputs/dynamic_compare_20261125'
arm=out/'rviz_runs/v4/arm_moving'; repeat=out/'rviz_runs/repeats/v4_arm_moving_2'; cross=out/'rviz_runs/v4/crossing'
def load(p,key): return json.load((p/key).open())
def csvread(p,n):
    with (p/n).open() as file:return list(csv.DictReader(file))
j=load(arm,'runtime_vehicle_params.json')
c=j['whole_body_mppi']
m=PiperArmModel.from_parameters(j['remani_planner_node'],ROOT/'src/my_description/robot/mm.urdf',ROOT/'src/mm_remani/config/mppi_shoulder_wrist_proxy.json')
k=WholeBodyMPPI(m,c['base_limits'],(m.lower,m.upper,c['arm_velocity'],c['arm_acceleration']),c['postures'],horizon=c['horizon'],step=1./c['rate_hz'],random_samples=c['random_samples'])
q0=np.array(load(arm,'experiment.json')['initial_arm_rad'])
def state_sampler(p):
    rows=csvread(p,'state.csv');times=np.array([float(r['t']) for r in rows])
    values=np.array([[float(r[key]) for key in ('x','y','yaw','v','w',*['joint%i'%n for n in range(1,7)])] for r in rows])
    start=load(p,'result.json')['start_time_s'] if (p/'result.json').exists() else float(next(json.loads(l)['data']['start_time_s'] for l in (p/'control_events.jsonl').open() if json.loads(l)['kind']=='scene' and isinstance(json.loads(l)['data'],dict) and json.loads(l)['data'].get('start_time_s') is not None))
    return lambda ros: np.array([np.interp(ros-1000.-start,times,col) for col in values.T])
arm_at=state_sampler(arm); rep_at=state_sampler(repeat);cross_at=state_sampler(cross)
acap=load(arm,'overhead_field_capture.json'); rep_app=load(repeat,'obstacle_appearance.json')['t']
frames=[(r['elapsed_since_actor_appearance_s'],Snapshot.decode(np.load(arm/r['file'])['wire'])) for r in acap['records']]
actual=[]
for file in sorted((repeat/'raw_scan_audit').glob('*.npz')):
    scan=np.load(file); stamp=float(scan['stamp']); dt=stamp-1000.-rep_app; st=rep_at(stamp); point_ret=RecentUpperReturns()
    cloud=scan['lidar']@scan['rotation'].T+scan['translation'];point_ret.update(stamp,cloud)
    field=min(frames,key=lambda pair:abs(pair[0]-dt))[1]
    samples=np.tile([*st[:3],.2,0.,.2],(k.H+1,1)); samples[:,:2]+=np.arange(k.H+1)[:,None]*.2*k.dt*np.array([np.cos(st[2]),np.sin(st[2])])
    hazard=k.overhead_on_route(st,q0,field,dict(gear=1,base_samples=samples))
    proof=None if hazard is None else point_ret.evidence(stamp+.03,hazard[0],m.body_spheres(st[5:11],st[:3]),len(m.fixed_spheres))
    actual.append(dict(relative_s=round(dt,3),raw_coordinate_frame=str(scan['frame']),stamp=stamp,
                       has_esdf_arm_witness=hazard is not None,passes=proof is not None,evidence=proof))
a=load(cross,'obstacle_appearance.json'); ac=a['actor']; crossing_t=a['t']
walls=np.array([(x,y,z) for x in np.arange(-4,4.001,.08) for y in (-3.,3.) for z in np.arange(.1,1.61,.12)]
              +[(x,y,z) for x in (-4.,4.) for y in np.arange(-3,3.001,.08) for z in np.arange(.1,1.61,.12)],dtype=np.float32)
cc=load(cross,'result.json'); offset=np.array(cc['base_to_lidar_xyz_m']);R=euler_matrix(*np.deg2rad(cc['base_to_lidar_rpy_deg']))[:3,:3]
out_rows=[]
for raw in csvread(cross,'sensor_visibility.csv'):
    stamp=float(raw['stamp_ros_s']); dt=stamp-1000.-crossing_t
    if not (0.<=dt<=11.9 or 21<=dt<=25 or 43<=dt<=45 or 68<=dt<=70):continue
    st=cross_at(stamp); theta=st[2]; turn=euler_matrix(0,0,theta)[:3,:3]; origin=np.r_[st[:2],.115]+turn@offset
    y=-1.75+.42*dt; actor=None
    if y<3.2:
        actor=dict(ac,center=[ac['center'][0],y,.78])
    local,vis=sensed_cloud(walls,actor,st,offset,.115,'mid360',R)
    cloud=local@(turn@R).T+origin
    latest=RecentUpperReturns(); latest.update(stamp,cloud)
    # An aligned challenge at arm height directly on the measured person's surface.
    # After departure, test the old route crossing where old occupancy still exists.
    center=np.array([ac['center'][0], y if actor else 0.,1.12])
    proof=latest.evidence(stamp+.03,center,m.body_spheres(st[5:11],st[:3]),len(m.fixed_spheres))
    out_rows.append(dict(relative_s=round(dt,3),actor_count_logged=int(raw['actor_visible_points']),
                        actor_count_recomputed=vis['actor_visible_points'],wall_count_delta=int(vis['static_visible_points'])-int(raw['static_visible_points']),
                        passes=proof is not None))
summary=dict(actual_high_frames=len(actual),actual_high_early_confirmed=sum(r['passes'] for r in actual if 0<=r['relative_s']<2.7),
             actual_high_late_confirmed=sum(r['passes'] for r in actual if r['relative_s']>20),
             crossing_visible_test_frames=sum(r['actor_count_logged']>0 for r in out_rows),
             grounded_person_confirmed=sum(r['passes'] for r in out_rows if r['actor_count_logged']>0),
             empty_postdeparture_confirmed=sum(r['passes'] for r in out_rows if r['relative_s']>15),
             matching_actor_counts=sum(r['actor_count_logged']==r['actor_count_recomputed'] for r in out_rows),crossing_total=len(out_rows))
dump=dict(summary=summary,actual_high_frames=actual,crossing_sensor_reconstruction=out_rows,
          high_witness='real full control ESDF from v4 formal matched by elapsed appearance to separately measured repeat ROS scans and acquisition-time world TF',
          crossing='same sensing function and recorded poses, logged vs reproduced point counts saved; this is an offline replay, not recorded raw crossing data')
(HERE/'admission_check.json').write_text(json.dumps(dump,indent=2)+'\n'); print(summary)

"""Recheck three recorded standby failures after deleting only the audited false voxel."""
from pathlib import Path
import json
import sys
import numpy as np
import rosbag
import rospy
import yaml
from scipy.ndimage import distance_transform_edt, map_coordinates
from tf.transformations import euler_from_quaternion

from replay_incident import DATA, WS, wire_array

sys.path.insert(0, str(WS/'src/mm_remani/scripts/mppi'))
from active_arm_model import PiperArmModel
from active_arm_mppi import Snapshot
from standby_whole_body_mppi import StandbyWholeBodyMPPI

HERE = Path(__file__).resolve().parent
source = json.loads((HERE/'standby_map_result.json').read_text())
start = source['t0']
targets = {entry['seq']:entry for entry in source['decisions'] if entry['cell_centers_and_change']}
changed_voxel = np.array([.375,-2.075,.225])
config = yaml.safe_load((DATA/'meta/start-params.yaml').read_text())
planner = config['remani_planner_node']
model = PiperArmModel.from_parameters(planner)
model.lower[5] = max(model.lower[5], -.35)
model.upper[5] = min(model.upper[5], .35)
cfg = config['whole_body_mppi']
lower, upper = model.lower, model.upper
kernel = StandbyWholeBodyMPPI(model, cfg['base_limits'],
    (lower, upper, np.array(cfg['arm_velocity']), np.array(cfg['arm_acceleration'])),
    cfg['postures'], horizon=cfg['horizon'], step=1./cfg['rate_hz'], config=cfg.get('standby',{}))
cap = planner['grid_map']['esdf_distance_cap']
records = []
statuses = []
feedback = {}
for f in (5, 6):
    with rosbag.Bag(str(DATA/('core_%d.bag'%f))) as bag:
        for topic,msg,t in bag.read_messages(['/mppi/status','/planning/finish','/mm/joint_states','/odom']):
            if topic == '/mppi/status':
                d=json.loads(msg.data)
                statuses.append((t.to_sec(),d))
            elif topic == '/planning/finish' and msg.data:
                finish=t.to_sec()
            elif topic == '/mm/joint_states':
                feedback[('arm',msg.header.stamp.to_nsec())]=np.array([
                    msg.position[msg.name.index('joint'+str(i))] for i in range(1,7)])
            elif topic == '/odom':
                p=msg.pose.pose.position
                q=msg.pose.pose.orientation
                yaw=euler_from_quaternion([q.x,q.y,q.z,q.w])[2]
                feedback[('base',msg.header.stamp.to_nsec())]=np.array([p.x,p.y,yaw])
anchor_status=next(s for t,s in statuses if t>=finish and s.get('reference_source')=='standby')
inputs=anchor_status['candidate_diagnostics']['capture_inputs']
def stamped(kind, t):
    key=min((key for key in feedback if key[0]==kind),key=lambda key:abs(key[1]-round(t*1e9)))
    assert abs(key[1]/1e9-t)<1e-6
    return feedback[key]
ref=np.tile(np.r_[stamped('base',inputs['base_stamp']),0.], (2,1))
arm=stamped('arm',inputs['joint_stamp'])
for t,status in statuses:
    if status['state']!='no_feasible_candidate':continue
    d=status['candidate_diagnostics']
    if int(d['snapshot_header'][29]) in targets:
        records.append((t,d))
assert len(records)==3
snapshots={}
wanted={int(d['snapshot_header'][2]) for _,d in records}
for f in (5,6):
    with rosbag.Bag(str(DATA/('geometry_%d.bag'%f))) as bag:
        prev=None
        for _,raw,t in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
            a=wire_array(raw);h=a[:32]
            if int(h[2]) not in wanted and not h[20]:continue
            if h[20]:
                prev=Snapshot.decode(a)
            if int(h[2]) in wanted:
                captured=Snapshot.decode(a,prev)
                captured.hold_obstacle_endpoint_in_preview=cfg['hold_obstacle_endpoint_in_preview']
                snapshots[int(h[2])]=captured
assert set(snapshots)==wanted
rows=[]
for stamp,d in records:
    h=np.array(d['snapshot_header']); n=snapshots[int(h[2])]
    assert n.header[2]==h[2] and n.header[29]==h[29]
    entries=targets[int(h[29])]['cell_centers_and_change']
    assert len(entries)==1 and np.allclose(entries[0], [*changed_voxel,-1])
    shape=np.array(n.distance.shape)
    target_cell=np.rint((changed_voxel-h[8:11])/h[11]-.5).astype(int)
    ix=tuple(target_cell)
    assert abs(n.distance[ix])<1e-9
    occupied=n.distance<=1e-9
    occupied[ix]=False
    coords=np.indices(shape); dist_target=h[11]*np.linalg.norm(coords-target_cell[:,None,None,None],axis=0)
    impacted=(abs(n.distance-dist_target)<1e-8)&(n.distance<cap-1e-8)
    other=distance_transform_edt(~occupied)*h[11]
    modified=n.distance.copy()
    updated=np.minimum(other,cap)
    # Source map z spans the full recorded ESDF. Every query where the
    # deletion increases a value is closer to the next occupied cell or
    # distance cap than to the closest possible unrecorded horizontal cell.
    edge=np.minimum(np.min(coords[:2]+1,axis=0),np.min(shape[:2,None,None,None]-coords[:2],axis=0))*h[11]
    assert np.all(updated[impacted]<=edge[impacted]+1e-8)
    modified[impacted]=updated[impacted]
    corrected=Snapshot(n.header,modified,n.groups,n.hold_obstacle_endpoint_in_preview,n.track_ids)
    state=np.array(d['measured_state'])
    now=d['plan_time']
    body=kernel.collision_geometry(state[None,:])[0]
    controls,labels=kernel.proposals(state,ref,arm)
    expect_labels=d['structured_labels'][:len(labels)]
    assert [list(label) for label in labels]==expect_labels
    stats=[]
    for snap in (n,corrected):
        initial=float(snap.query(body,now)[0][0])
        assert not snap.groups
        fractional=(body[0,:,:3]-h[8:11])/h[11]-.5
        radii=body[0,:,3].copy(); radii[:47]+=h[11]
        distances=map_coordinates(snap.distance,fractional.T,order=1,prefilter=False)
        sphere=int(np.argmin(distances-radii))
        assert abs(initial-(distances-radii)[sphere])<1e-9
        seeds=np.argwhere(snap.distance<=1e-9)
        nearest=seeds[np.argmin(np.linalg.norm(seeds-fractional[sphere],axis=1))]
        _,valid,_,_=kernel.evaluate(state,controls,ref,arm,snap,now)
        stats.append(dict(current_state_clearance_m=initial,
            closest_sphere_index=sphere, closest_sphere_world_xyz=body[0,sphere,:3].tolist(),
            nearest_remaining_occupied_center_xyz=(h[8:11]+(nearest+.5)*h[11]).tolist(),
            valid_labels=[list(labels[i]) for i in np.flatnonzero(valid)],
            external_gaps_m=kernel.last_external_gaps.tolist(),
            configuration_gaps_m=kernel.last_evaluation_diagnostics['configuration_gaps']))
    old=np.array(d['structured_external_gaps'][:len(labels)])
    error=float(np.max(abs(old-stats[0]['external_gaps_m'])))
    assert error<1e-9
    rows.append(dict(recorded_t=stamp-start,field_sequence=int(h[29]),
        point_count=int(h[13]), evaluated_candidates=len(labels),
        saved_candidates=len(d['structured_labels']), past_candidate=d['structured_labels'][len(labels):],
        original_gap_reconstruction_max_error_m=error, before=stats[0], after=stats[1]))
summary=dict(method='Exact recorded snapshot and measured robot state. Native map before/after supplies one removed cell. Preserve every other ESDF value unless the removed cell was its nearest seed. Verify crop bounds before setting any distance. Reconstruct the first post-finish measured standby anchor from source-stamped odometry/joints. Recheck deterministic structured rollouts including braking with the deployed kernel. No historical random draws, previous-command warm start, actuator delivery or subsequent trajectory is inferred.', removed_cell_world=changed_voxel.tolist(),rows=rows)
(HERE/'standby_clearance.json').write_text(json.dumps(summary,indent=2)+'\n')
for r in rows:
    print(r['recorded_t'],r['original_gap_reconstruction_max_error_m'],r['before']['current_state_clearance_m'],r['after']['current_state_clearance_m'],len(r['after']['valid_labels']))

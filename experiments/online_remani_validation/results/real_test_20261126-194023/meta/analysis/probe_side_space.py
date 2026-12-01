"""Spatial counterfactual at two standstill observations. Nothing is sent to ROS."""
from pathlib import Path
from datetime import datetime
import json, struct, sys
import numpy as np
import rosbag
import yaml
from scipy.interpolate import CubicHermiteSpline

HERE=Path(__file__).resolve().parent
RUN=HERE.parent.parent
WS=next(p for p in HERE.parents if (p/'src/mm_remani').exists())
sys.path.insert(0,str(WS/'src/mm_remani/scripts/mppi'))
from active_arm_model import PiperArmModel
from active_arm_mppi import Snapshot

def wire(raw):
    data=raw[1]; offset=4
    for _ in range(struct.unpack_from('<I',data,0)[0]):
        offset+=12+struct.unpack_from('<I',data,offset)[0]
    return np.frombuffer(data,dtype='<f8',offset=offset+8,count=struct.unpack_from('<I',data,offset+4)[0])
def wall(t):return datetime.fromtimestamp(t).astimezone().isoformat(timespec='milliseconds')
def sec(s):return datetime.fromisoformat('2026-11-26T'+s+'+08:00').timestamp()
def most_recent(topic,at):return max((m for m in states[topic] if m[0]<=at),key=lambda r:r[0])
def sample(sn,q,pose,goal,person):
    axis=(goal-pose[:2])/np.linalg.norm(goal-pose[:2])
    left=np.array([-axis[1],axis[0]])
    advance=float((person-pose[:2])@axis)
    tangent=np.array([np.cos(pose[2]),np.sin(pose[2])])
    data=[]
    for behind in (.25,.40,.60,.85,1.10):
        for offset in np.round(np.arange(-1.2,1.201,.1),3):
            early=pose[:2]+advance*axis+offset*left
            late=pose[:2]+(advance+behind)*axis
            spline=CubicHermiteSpline([0,advance,advance+behind],np.array([pose[:2],early,late]),np.array([tangent,axis,axis]),axis=0)
            u=np.linspace(0,advance+behind,int((advance+behind)/.01)+1)
            xy=spline(u); vel=spline.derivative()(u);yaw=np.arctan2(vel[:,1],vel[:,0])
            poses=np.column_stack([xy,yaw])
            spheres=model.body_spheres(np.tile(q,(len(poses),1)),poses)
            f=(spheres[:,:,:3]-sn.header[8:11])/sn.header[11]-.5
            inside=bool(np.all((f>=0)&(f<np.array(sn.distance.shape)-1)))
            # Check the same instantaneous ESDF, moving points and current time margin at every pose.
            gaps=sn.query(spheres,sn.header[3])[0]
            data.append({'lateral_m':float(offset),'distance_beyond_actor_plane_m':behind,'inside_observed_field':inside,
                         'minimum_external_gap_m':float(gaps.min()) if inside else None,
                         'step_max_m':float(np.linalg.norm(np.diff(xy,axis=0),axis=1).max())})
    return data,advance
if __name__=='__main__':
    targets=[(sec('19:46:30'),1199),(sec('19:47:44'),2384)]
    p=yaml.safe_load((RUN/'meta/vehicle-feedback-params.yaml').read_text())
    model=PiperArmModel.from_parameters(p['remani_planner_node'])
    states={n:[] for n in ['/odom','/mm/joint_states','/move_base_simple/goal']}
    for file in sorted(RUN.glob('core_*.bag')):
        with rosbag.Bag(str(file)) as bag:
            for n,m,t in bag.read_messages(list(states)):
                stamp=t.to_sec()
                if n!='/move_base_simple/goal' and not any(-.8<stamp-a<.1 for a,_ in targets):continue
                if n=='/odom':
                    o=m.pose.pose; z=o.orientation
                    val=[o.position.x,o.position.y,np.arctan2(2*(z.w*z.z+z.x*z.y),1-2*(z.y*z.y+z.z*z.z))]
                elif n=='/mm/joint_states':val=[m.position[m.name.index('joint'+str(i))] for i in range(1,7)]
                else:val=[m.pose.position.x,m.pose.position.y]
                states[n].append((stamp,np.array(val)))
    captures={}
    for path in sorted(RUN.glob('geometry_*.bag')):
        with rosbag.Bag(str(path)) as bag:
            if not bag.get_message_count():continue
            if not any(bag.get_start_time()-.2<=a<=bag.get_end_time()+.2 for a,_ in targets):continue
            prev=None
            for _,raw,t in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
                a=wire(raw);h=a[:32]
                if h[20]==1:prev=Snapshot.decode(a)
                for target,track in targets:
                    if target-.15<=t.to_sec()<=target and prev is not None:
                        sn=Snapshot.decode(a,prev)
                        if sn.fresh(t.to_sec()) and track in sn.track_ids:
                            captures[target]=(sn,t.to_sec(),track)
    assert len(captures)==len(targets)
    result=[]
    for key,(sn,t,track) in sorted(captures.items()):
        tq,q=most_recent('/mm/joint_states',t);tb,pose=most_recent('/odom',t);_,goal=most_recent('/move_base_simple/goal',t)
        clouds=[tree.data for i,(_,tree) in zip(sn.track_ids,sn.groups) if i==track]
        person=np.concatenate(clouds).mean(axis=0)[:2]
        samples,advance=sample(sn,q,pose,goal,person)
        rows=[r for r in samples if r['inside_observed_field']]
        ok=[r for r in rows if r['minimum_external_gap_m']>0.]
        result.append({'receive_time':wall(t),'field_stamp':wall(sn.header[3]),'scan':int(sn.header[29]),'track':track,
                       'q_rad':q.tolist(),'posture_internal_min_gap_m':float(model.configuration_gaps_batch(q[None])[0]),
                       'base_xy_yaw':pose.tolist(),'arm_age_s':t-tq,'odom_age_s':t-tb,'goal_xy':goal.tolist(),
                       'actor_xy':person.tolist(),'actor_ahead_m':advance,'field_origin':sn.header[8:11].tolist(),
                       'field_shape':list(sn.distance.shape),'positive_instantaneous_clearance_count':len(ok),'fully_observed_count':len(rows),
                       'best_observed':max(rows,key=lambda r:r['minimum_external_gap_m']) if rows else None,'curves':samples})
    (HERE/'side_space.json').write_text(json.dumps({'method':'Instantaneous geometric sample only. Cubic Hermite arcs from the recorded base to a lateral waypoint at the track plane and back to the start-to-goal chord. All 67 base/arm spheres use the unchanged recorded world ESDF, track points, margin and actual frozen arm. Entire spheres-center query region must be covered. No future motion, actuator reachability, braking, or closed-loop feasibility is asserted. Relative offsets are left-positive facing the goal.','frames':result},indent=2)+'\n')
    for r in result:
        print(r['receive_time'],r['positive_instantaneous_clearance_count'],r['fully_observed_count'],r['best_observed'])

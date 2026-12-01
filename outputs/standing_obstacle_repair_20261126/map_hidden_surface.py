"""Does the new map retain previously observed points on a person who stays?
Use archived sensor observations, plant TF, actor geometry and sensor FOV.
"""
from pathlib import Path
import sys,json
import numpy as np
import rosbag
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from replay_stationary_margin import OUT,WS,Snapshot,wire
from check_center_residue import distance
sys.path.insert(0,str(WS/'src/mm_remani/scripts'))
from dynamic_rviz_scene import box_occludes,world_points_in_lidar

def analyze(folder):
    p=OUT/folder
    event=json.loads((p/'obstacle_appearance.json').read_text())
    result=json.loads((p/'result.json').read_text())
    off=np.array(result['base_to_lidar_xyz_m']);height=result['lidar_ground_z_m']-off[2]
    mount=Rotation.from_euler('xyz',result['base_to_lidar_rpy_deg'],degrees=True).as_dcm()
    actor=event['actor']; start=event['t']+abs(actor['center'][1]/actor['velocity'][1])+1000.
    actor['center'][1]=0.
    seen={}; dwell=None; before=None;records=[];last_t=-1.;prev=None;last_dynamic=0.
    with rosbag.Bag(str(p/'planning.bag')) as bag:
        for topic,raw,ts in bag.read_messages(['/mppi/collision_snapshot','/sim/odom'],raw=True):
            if topic.endswith('odom'):
                msg=raw[-1]().deserialize(raw[1]);quat=msg.pose.pose.orientation;base=msg.pose.pose.position
                before=np.array([base.x,base.y,Rotation.from_quat([quat.x,quat.y,quat.z,quat.w]).as_euler('xyz')[2]])
                continue
            a=wire(raw)
            if prev is None and not a[20]:continue
            prev=Snapshot.decode(a,prev);stamp=a[18]
            if stamp<=start+.5 or not prev.groups or before is None or stamp==last_dynamic:continue
            last_dynamic=stamp
            pts=np.vstack([tree.data for _,tree in prev.groups]);box=np.array(actor['center'])
            mask=np.max(abs(pts-box)-np.array(actor['size'])/2.,axis=1)<.003
            for pt,old_gap in zip(pts[mask], distance(prev,pts[mask])):
                key=tuple(np.round(pt/.01).astype(int));seen[key]=(pt.copy(),stamp,float(old_gap))
            if stamp-last_t < 2.: continue
            last_t=stamp; historical=[pt for pt,t,old_gap in seen.values() if stamp-t>=2. and old_gap<=.034]
            if not historical:continue
            h=np.array(historical);nearest=cKDTree(pts).query(h)[0];h=h[nearest>.06]
            if not len(h):continue
            coords,origin=world_points_in_lidar(h,before,off,height,mount)
            elev=np.rad2deg(np.arctan2(coords[:,2],np.hypot(coords[:,0],coords[:,1])))
            outside=(elev>52.) | (elev< -7.)
            obscured=box_occludes(h,origin,actor)
            sample=h[outside|obscured]
            if len(sample):
                gaps=distance(prev,sample);finite=gaps[np.isfinite(gaps)]
                records.append(dict(t=stamp,points=int(len(finite)),outside_vertical_fov=int(outside.sum()),occluded_by_box=int(obscured.sum()),still_within_5cm=int((finite<=.05).sum()),still_within_10cm=int((finite<=.10).sum()),example=[*sample[np.argmin(gaps)].tolist(),float(np.nanmin(gaps))],maximum_map_distance=float(finite.max()) if len(finite) else None))
    print(folder,len(records),records[:1],records[-1:]);print(sum(q['points'] for q in records),sum(q['still_within_5cm'] for q in records))
    (p/'hidden_stationary_surface.json').write_text(json.dumps(dict(method='Historical scan points on truth surface with map clearance <=3.4cm at last observation, absent >=2s, >6 cm from any current returns, currently occluded or outside the calibrated lidar vertical FOV. Underlying map observations only, no motion commands.',records=records),indent=2)+'\n')
if __name__=='__main__':analyze(sys.argv[1])

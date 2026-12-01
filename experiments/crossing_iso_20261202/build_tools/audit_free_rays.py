"""Offline audit of individual crossing-corridor measured hit voxels and subsequent rays."""
import argparse
import csv
import ctypes
import json
import re
import subprocess
import tempfile
import sys
from pathlib import Path

import numpy as np
import rosbag
from scipy.spatial.transform import Rotation

lab=Path(__file__).resolve().parent
repo=lab.parents[2]
sys.path.insert(0,str(repo/'src/mm_remani/scripts'))
from dynamic_rviz_scene import sensed_cloud

dims=(24,20,15)
origin_cell=np.array([24,-10,2])
centres=(np.indices(dims).reshape(3,-1).T+origin_cell+.5)*.05
_tmp = tempfile.TemporaryDirectory(prefix='mppi-ray-audit-')
lib_path = Path(_tmp.name)/'audit_rays.so'
env_src = repo/'src/mm_remani_planner/plan_env'
subprocess.run(['g++', '-std=c++14', '-O2', '-shared', '-fPIC', '-I/usr/include/eigen3',
                '-I'+str(env_src/'include'), str(lab/'audit_rays.cpp'),
                str(env_src/'src/raycast.cpp'), '-o', str(lib_path)], check=True)
lib=ctypes.CDLL(str(lib_path))
double=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.audit_frame.argtypes=[double,double,ctypes.c_int,np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')]
lib.audit_frame.restype=None

def quaternion(q):
    return Rotation.from_quat([q.x,q.y,q.z,q.w]).as_dcm()

def exact_transforms(bag):
    poses={}
    mount=None
    identity=False
    for _,m,_ in bag.read_messages(['/tf','/tf_static']):
        for transform in m.transforms:
            parent=transform.header.frame_id;child=transform.child_frame_id
            tr=transform.transform.translation
            xyz=np.array([tr.x,tr.y,tr.z])
            rot=quaternion(transform.transform.rotation)
            if (parent,child)==('base_link','livox_frame'):mount=xyz,rot
            if (parent,child)==('world','odom'):identity=np.allclose(xyz,0) and np.allclose(rot,np.eye(3))
            if (parent,child)==('odom','base_link'):
                poses[round(transform.header.stamp.to_sec(),6)]=(xyz,rot)
    assert identity and mount is not None
    return poses,mount

def data(run,bag,raw,t0):
    meta=json.loads((run/'result.json').read_text())
    poses,mount=exact_transforms(bag)
    if raw:
        assert '/sim/cloud' in bag.get_type_and_topic_info().topics,'/sim/cloud absent'
        def stream():
            for _,msg,_ in bag.read_messages(['/sim/cloud']):
                assert msg.header.frame_id=='livox_frame' and (msg.point_step,msg.is_bigendian)==(12,False)
                yield msg.header.stamp.to_sec(),np.frombuffer(msg.data,np.float32).reshape(-1,3)
    else:
        with (run/'sensor_visibility.csv').open() as f: sightings=list(csv.DictReader(f))
        boxes=np.genfromtxt(run/'obstacles.csv',names=True,delimiter=',')
        hx,hy=4.,3. # verified in source run; same sampled surfaces as standby_simulator
        walls=np.array([(x,y,z) for x in np.arange(-hx,hx+.001,.08) for y in (-hy,hy)
            for z in np.arange(.1,1.61,.12)]+[(x,y,z) for x in (-hx,hx) for y in np.arange(-hy,hy+.001,.08)
            for z in np.arange(.1,1.61,.12)],dtype=np.float32)
        appearance=json.loads((run/'obstacle_appearance.json').read_text())['actor']
        assert appearance['id']==1
        def stream():
            for sight in sightings:
                t=float(sight['stamp_ros_s'])
                if not (t0+2<=t<=t0+29):continue
                pose=poses.get(round(t,6))
                if pose is None:continue
                p,r=pose
                act=None
                if sight['actor_present']=='True':
                    act={'id':1,'center':[np.interp(t-t0,boxes['t'],boxes[k]) for k in 'xyz'],'size':appearance['size']}
                s=np.array([p[0],p[1],np.arctan2(r[1,0],r[0,0])])
                cloud,vis=sensed_cloud(walls,act,s,mount[0],p[2],'mid360',mount[1])
                yield t,cloud
    stamps=[];frames=[];missed=0
    for t,cloud in stream():
        t=round(t,6)
        if not (t0+2<=t<=t0+29):continue
        pose=poses.get(t)
        if pose is None:missed+=1;continue
        p,r=pose;origin=np.ascontiguousarray(p+r@mount[0])
        keep=(np.abs(cloud)<[8.,8.,3.]).all(axis=1)
        world=np.ascontiguousarray(cloud[keep]@(r@mount[1]).T+origin)
        assert len(world)<=21000
        f=np.zeros(len(centres),np.uint8)
        lib.audit_frame(origin,world,len(world),f)
        frames.append(f);stamps.append(t)
    return np.array(stamps),np.stack(frames),missed

def report(run,raw):
    result=json.loads((run/'result.json').read_text())
    t0=1000+result['start_time_s']
    with rosbag.Bag(str(run/'planning.bag')) as bag:
        t,frames,missed=data(run,bag,raw,t0)
    def stats(at,center,pos_radius):
        relevant=t<=at
        if not np.any(relevant):return {}
        v=frames[relevant]
        times=t[relevant]
        region=np.linalg.norm(centres-center,axis=1)<=pos_radius
        # Hit dominates any miss on the same scan, as in live_map.
        hit=(v[:,region]&1)>0; ever=hit.any(0)
        ids=np.arange(len(region))[region][ever]
        if not len(ids):return {'ever_hit_voxels':0}
        last=np.max(np.where(hit[:,ever],times[:,None],-np.inf),axis=0)
        newer=times[:,None]>last[None,:]
        raw_pass=((v[:,ids]&2)>0)&newer
        native_pass=((v[:,ids]&4)>0)&newer
        denom=len(ids)
        return {'ever_hit_voxels':denom,'last_hit_more_than_0.3s':int(np.sum(last<at-.3)),
                'with_geometric_free_ray_after_last_hit':int(raw_pass.any(0).sum()),
                'with_3_or_more_later_free_scan_frames':int(np.sum(raw_pass.sum(0)>=3)),
                'with_native_traversal_after_last_hit':int(native_pass.any(0).sum()),
                'with_geometric_ray_but_no_native_traversal':int(np.sum(raw_pass.any(0)&~native_pass.any(0))),
                'without_any_geometric_free_ray':int((~raw_pass.any(0)).sum()),
                'one_example_geometric_ray_no_native_xyz':next((centres[i].round(3).tolist() for i in ids[raw_pass.any(0)&~native_pass.any(0)]),None),
                'one_example_no_return_ray_xyz':next((centres[i].round(3).tolist() for i in ids[~raw_pass.any(0)]),None)}
    probes=[]
    for line in (run/'launch.log').read_text().splitlines():
        match=re.search(r', ([0-9.]+)\]: (check(?:Car|Mani)ObsCollision.*?)pt[:=] ?\[([^\]]+)\].*?safe_dist[:=] ([0-9.]+)',line)
        if match is None:
            match=re.search(r', ([0-9.]+)\]: (check(?:Car|Mani)ObsCollision.*?)pt[:=] ?\[([^\]]+)\].*?safe_dist[:=] ?([0-9.]+)',line)
        if not match:continue
        at=float(match[1]);p=np.fromstring(match[3],sep=',');safe=float(match[4])
        if not (t0+3<=at<=t[-1]) or not (1.2<=p[0]<=2.4 and abs(p[1])<=.55 and p[2]<.85):continue
        radius=safe+.5*.05*np.sqrt(3)+.01 # include log rounding and support of one voxel, not an exact hit witness
        probes.append(dict(t_from_start=round(at-t0,3),sphere_center=p.tolist(),search_radius_m=round(radius,4),
                           samples=stats(at,p,radius)))
    live=[]
    for line in (run/'launch.log').read_text().splitlines():
        match=re.search(r'LiveCollisionStop.*?checked_at=([0-9.]+).*?voxel_center=\[([^\]]+)\]',line)
        if not match:continue
        at=float(match[1]);cell=np.fromstring(match[2],sep=' ')
        if not np.isfinite(cell).all() or len(cell)!=3:continue
        ranges=np.linalg.norm(centres-cell,axis=1)
        if ranges.min()>.001:continue
        idx=np.argmin(ranges);hit_times=t[(frames[:,idx]&1)>0]
        prev=hit_times[hit_times<=at]
        if not len(prev):continue
        after=(t>prev[-1])&(t<=at)
        live.append(dict(t_from_start=round(at-t0,3),cell=cell.round(3).tolist(),last_hit=round(prev[-1]-t0,3),
            geometric_free_ros_times=t[after&((frames[:,idx]&2)>0)].round(3).tolist(),
            native_free_ros_times=t[after&((frames[:,idx]&4)>0)].round(3).tolist()))
    common=[]
    for rel in (10,12,14,16,18,20):
        common.append(dict(t=rel, **stats(t0+rel,np.array([1.77,0.,.32]),.38)))
    audit={'scan_source':'recorded_raw_sim_cloud' if raw else 'sensor-simulator reconstruction, same function and exact stamped bag TF, not original cloud',
           'scan_count':len(t),'tf_missing':missed,'native_scope':'offline replay of original sensor flags plus raycaster; not committed ESDF occupancy; geometric ray requires 5 mm through voxel interior; no-return is not evidence of free space',
           'logged_exact_live_stop_voxels':live,'actual_sphere_probe_neighborhoods':probes,'fixed_central_corridor_diagnostic':common}
    out=lab/'logs'/('rays-'+run.name+('-raw' if raw else '-reconstructed')+'.json')
    out.write_text(json.dumps(audit,indent=2)+'\n');print(out)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);ap.add_argument('--reconstruct',action='store_true')
    ns=ap.parse_args();report(ns.run,not ns.reconstruct)

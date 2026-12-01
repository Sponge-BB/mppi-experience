"""Replay the 15:10 experiment up to t=70 s with the deployed occupancy updater.
Run after `source devel/setup.bash`, with a private loopback ROS master and the
native_map.cpp test adapter from diagnostics/real-front-self-20261125/ray_replay.
The .so path is the first argument; writes the JSON result next to this script.
"""
from collections import Counter
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys
from urllib.parse import urlparse

import numpy as np
import rosbag
import rospy
import yaml

OUT = Path(__file__).resolve().parent
WS = OUT.parents[3]
DATA = WS/'experiments/online_remani_validation/results/real_test_20261125-151031'
sys.path.insert(0, str(WS/'diagnostics/real-lidar-20261125/self_filter'))
from compare_local_filters import tf_paths, xyz
sys.path.insert(0, str(WS/'src/mm_remani/scripts'))
from velodyne_transformer import front_mount_echo_indices, mapping_voxel_indices

FULL = '/velodyne_points'
SPARSE = '/velodyne_points_mapping'
SNAP = '/mppi/collision_snapshot'
ORIGIN = np.array([-7.5, -5., 0.]); SIZE = np.array([15., 10., 3.]); LOCAL = np.array([8., 8., 3.]); RES = .05

def load_native(path):
    assert urlparse(os.environ['ROS_MASTER_URI']).hostname in ('localhost', '127.0.0.1')
    lib = ctypes.CDLL(path)
    ptr = ctypes.c_void_p
    arr = np.ctypeslib.ndpointer(dtype='float64', flags='C_CONTIGUOUS')
    for name, inputs, result in (('setup', [ctypes.c_int], ptr), ('step', [ptr, arr, ctypes.c_int, arr], None),
                                 ('state', [ptr, arr], ctypes.c_int), ('destroy', [ptr], None)):
        fn = getattr(lib, name); fn.argtypes = inputs; fn.restype = result
    return lib

def wire_array(raw):
    data = raw[1]; off = 4
    for _ in range(struct.unpack_from('<I', data)[0]):
        off += 12 + struct.unpack_from('<I', data, off)[0]
    return np.frombuffer(data, '<f8', count=struct.unpack_from('<I', data, off+4)[0], offset=off+8)

def failures(base):
    records = []; p2 = []; status = Counter(); last_state = None; retry_example = None
    for path in sorted(DATA.glob('core_*.bag')):
        with rosbag.Bag(str(path)) as b:
            for topic, m, when in b.read_messages(['/rosout_agg','/mppi/status','/planning/trajectory','/planning/safety_speed_limit'],end_time=rospy.Time.from_sec(base+291)):
                t = when.to_sec()-base
                if topic == '/rosout_agg' and '[LiveCollisionStop]' in m.msg:
                    center = list(map(float,re.search(r'voxel_center=\[([^\]]+)', m.msg)[1].split()))
                    query = list(map(float,re.search(r'query=\[([^\]]+)', m.msg)[1].split()))
                    records.append(dict(t=round(t,3), fusion=float(re.search(r'fusion_stamp=([\d.]+)',m.msg)[1]),
                                        seq=int(re.search(r'obs=(\d+)',m.msg)[1]), center=center,query=query))
                if 267 <= t <= 290:
                    item = None
                    if topic == '/rosout_agg' and m.name=='/remani_planner_node' and any(x in m.msg for x in
                        ('MPPI withdrew','LiveCollisionStop','global planning retries after','No validated transient','Fresh perception, feedback and accepted','[DynamicPointFlow][active] collision')):
                        item = m.msg
                    if topic == '/mppi/status':
                        record = json.loads(m.data); state = record['state'];status[state] += 1
                        if state == 'braking_for_new_obstacle_scan' and retry_example is None:
                            diag = record['candidate_diagnostics']; base_xy = diag['measured_state'][:2]
                            retry_example = dict(t=round(t,3), base_xy=base_xy, gap_to_first_hit_xy_m=float(np.linalg.norm(np.array(base_xy)-records[0]['center'][:2])), dynamic_point_count=int(diag['snapshot_header'][13]), all_structured_bounds_ok=all(diag['structured_bounds_valid']), all_structured_stopped=all(diag['structured_braking_stopped']), structured_external_gap_range=[min(diag['structured_external_gaps']), max(diag['structured_external_gaps'])])
                        if state!=last_state and state in ('obstacle_stop_retry_exhausted','native_reference_cancelled'):item=state
                        last_state = state
                    if topic == '/planning/safety_speed_limit' and m.data<=0:item = m.data
                    if topic == '/planning/trajectory':item = {'action':m.action}
                    if item is not None:p2.append([round(t,3),topic,item])
    return records, dict(events=p2, mppi_status_counts=dict(status), first_braking_sample=retry_example)

def run():
    params = yaml.safe_load((DATA/'meta/start-params.yaml').read_text())['remani_planner_node']['grid_map']
    expect = dict(resolution=RES, ground_height=0., max_ray_length=4.5, use_load_map=False,p_min=.12,p_max=.9,p_occ=.8,p_hit=.65,p_miss=.35)
    assert all(params[k]==v for k,v in expect.items())
    assert [params['map_size_'+x] for x in 'xyz']==list(SIZE) and [params['local_update_range_'+x] for x in 'xyz']==list(LOCAL)
    with rosbag.Bag(str(DATA/'core_0.bag')) as b:t0=b.get_start_time()
    incidents, p2 = failures(t0)
    assert len(incidents)==2 and incidents[0]['seq']==803
    centers = np.ascontiguousarray([r['center'] for r in incidents]); poses=tf_paths([DATA/'core_0.bag',DATA/'core_1.bag'])
    lib = load_native(sys.argv[1]); summaries = {}; clouds = {}; counts = Counter(); recorded_dist = None
    for bagname in ['geometry_0.bag','geometry_1.bag']:
        with rosbag.Bag(str(DATA/bagname)) as b:
            for _,raw,_ in b.read_messages([SNAP],end_time=rospy.Time.from_sec(t0+70),raw=True):
                v=wire_array(raw);h=v[:32]
                if not h[4]:continue
                if h[20]:
                    ij=np.floor((centers-h[8:11])/h[11]).astype(int); dims=h[5:8].astype(int)
                    if (ij<0).any() or (ij>=dims).any():recorded_dist=None;continue
                    recorded_dist=v[32+7*int(h[12]+h[13]):].reshape(tuple(dims))[tuple(ij.T)].tolist()
                if recorded_dist is not None:summaries[int(h[29])] = (h[3],recorded_dist)
            for topic,m,when in b.read_messages([FULL, SPARSE],end_time=rospy.Time.from_sec(t0+70)):
                clouds.setdefault(m.header.stamp.to_nsec(),{})[topic]=(when.to_sec(),xyz(m).copy())
    maps=[lib.setup(min(summaries)-1),lib.setup(min(summaries)-1)]; times=[]; results=[]; endpoints=[]
    counts['full_sparse_unpaired']=sum(len(pair)!=2 for pair in clouds.values())
    for stamp,pair in sorted(clouds.items()):
        if len(pair)!=2:continue
        pose=poses(stamp/1e9)
        if pose is None:counts['unavailable_initial_tf']+=1;continue
        org,rot,bp,br=pose; full=pair[FULL][1]; rt,sparse=pair[SPARSE]; world=rot.apply(full.astype(float))+org
        marked=front_mount_echo_indices(full.astype(float),world,br.as_dcm(),bp); keep=np.ones(len(full),bool); keep[marked]=False
        result=[]; at=[]
        for k,mask in enumerate((slice(None),keep)):
            points=full[mask]; w=world[mask]; valid=(np.abs(points)<LOCAL).all(axis=1)&(w[:,2]>=.15)
            idx=mapping_voxel_indices(w,org,RES,ORIGIN,SIZE,4.5,valid)
            if k==0:
                counts['exact_sparse_rebuild']+=int(np.array_equal(points[idx],sparse)); local=sparse; projected=rot.apply(sparse.astype(float))+org
                good=(np.abs(local)<LOCAL).all(axis=1)&(projected[:,2]>=.15);projected=projected[good];local=local[good]
            else:
                idx=idx[valid[idx]];projected=w[idx];local=points[idx]
            projected=np.ascontiguousarray(projected); lib.step(maps[k],projected,len(projected),org)
            result.append([lib.state(maps[k],c) for c in centers]); at.append([local[(np.abs(projected-c)<RES/2-1e-10).all(axis=1)].tolist() for c in centers])
        if any(at[0]) or any(at[1]): endpoints.append(dict(t=round(rt-t0,4),source=stamp/1e9,old_sensor_xyz=at[0],new_sensor_xyz=at[1]))
        counts['scans_replayed']+=1;counts['removed_pre_sparse_points']+=len(marked)
        times.append(rt);results.append(result)
    for m in maps:lib.destroy(m)
    times=np.asarray(times);results=np.asarray(results);assert np.all(np.diff(times)>0)
    comparisons=[]
    for seq,(fusion,distances) in sorted(summaries.items()):
        i=np.searchsorted(times,fusion,side='right')-1
        if i<0 or fusion-times[i]>.14:continue
        measured=[int(abs(x)<1e-7) for x in distances]
        comparisons.append(dict(seq=seq,fusion_t=round(fusion-t0,3),source_receive_t=round(times[i]-t0,3),recorded_distance=distances,measured=measured,old=results[i,0].tolist(),new=results[i,1].tolist()))
    for k,hit in enumerate(incidents):
        row=next(r for r in comparisons if r['seq']==hit['seq']);hit['at_recorded_fusion']=row
        hit['next_second']= [r for r in comparisons if hit['seq']<r['seq']<=hit['seq']+10]
    data=dict(recording=DATA.name,time_origin=t0,limits='Starts with empty unknown raw map at first paired source-stamped 6D TF; no map prior configured. Published 5cm ESDF zero is an independent occupancy proxy; native voxel raw collision message also checks the actual occupied cell for that sequence. Reconstructed on original vehicle trajectory, not a new closed-loop NAV run. -1 in native replay = unknown, 0 = free, 1 = occupied.',
              runtime_sha256=hashlib.sha256((WS/'src/mm_remani/scripts/velodyne_transformer.py').read_bytes()).hexdigest(),
              mapping_library_sha256=hashlib.sha256((WS/'devel/lib/libplan_env.so').read_bytes()).hexdigest(),counts=dict(counts),incidents=incidents,source_endpoints=endpoints,
              recorded_old_match=[sum(r['measured'][k]==int(r['old'][k]==1) for r in comparisons) for k in range(len(centers))],compared_sequences=len(comparisons),
              corrected_occupied_frames=np.sum(results[:,1,:]==1,axis=0).tolist(),baseline_occupied_frames=np.sum(results[:,0,:]==1,axis=0).tolist(),p2=p2)
    (OUT/'incident_result.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print('counts',counts,'sources',[(r['t'],r['old_sensor_xyz'],r['new_sensor_xyz']) for r in endpoints], 'incidents', [r['at_recorded_fusion'] for r in incidents],flush=True)

if __name__=='__main__':run()

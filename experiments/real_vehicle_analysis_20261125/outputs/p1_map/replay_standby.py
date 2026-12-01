"""Check counterfactual raw map differences on the snapshots used by standby decisions."""
from bisect import bisect_left
from collections import Counter
import ctypes
import json
import sys

import numpy as np
import rosbag

from replay_incident import DATA, OUT, FULL, SPARSE, LOCAL, ORIGIN, RES, SIZE, front_mount_echo_indices, load_native, mapping_voxel_indices, tf_paths, xyz


def selected_snapshots(t0):
    decisions = []
    for path in sorted(DATA.glob('core_*.bag')):
        with rosbag.Bag(str(path)) as bag:
            for _, m, rt in bag.read_messages(['/mppi/status']):
                t = rt.to_sec()-t0
                if not (158 <= t <= 265 or 320 <= t <= 378):
                    continue
                d = json.loads(m.data)
                if d['state'] != 'no_feasible_candidate':
                    continue
                c = d['candidate_diagnostics']; h = c['snapshot_header']
                decisions.append(dict(t=round(t,4), fusion=h[3], seq=int(h[29]), measured_xy=c['measured_state'][:2], dynamic_points=int(h[13])))
    return decisions


def replay():
    with rosbag.Bag(str(DATA/'core_0.bag')) as bag:
        t0 = bag.get_start_time()
    decisions = selected_snapshots(t0)
    desired = sorted(set(d['fusion'] for d in decisions))
    get_pose = tf_paths(sorted(DATA.glob('core_*.bag')))
    lib = load_native(sys.argv[1]); array = np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    lib.changed.argtypes = [ctypes.c_void_p, ctypes.c_void_p, array, ctypes.c_int]; lib.changed.restype = ctypes.c_int
    initial = json.loads((OUT/'incident_result.json').read_text())['incidents'][0]['seq']
    # Use the initial sequence from the first valid map snapshot, as in the incident replay.
    from replay_incident import wire_array, SNAP
    with rosbag.Bag(str(DATA/'geometry_0.bag')) as bag:
        for _, raw, _ in bag.read_messages([SNAP], raw=True):
            h = wire_array(raw)[:32]
            if h[4]:
                initial = int(h[29])-1
                break
    maps = [lib.setup(initial), lib.setup(initial)]
    changes = {}; receipts = []; totals=Counter(); ready={}

    def process(stamp,pair):
        if len(pair)!=2:
            totals['unpaired'] += 1;return
        pose = get_pose(stamp/1e9)
        if pose is None:
            totals['tf_unavailable'] += 1;return
        org, rot, bp, br = pose; full = pair[FULL][1]; rt, sparse = pair[SPARSE]
        world = rot.apply(full.astype(float))+org
        marked = front_mount_echo_indices(full.astype(float),world,br.as_dcm(),bp)
        totals['removed_before_sparsity']+=len(marked)
        for k in range(2):
            if k==0 or len(marked)==0:
                w = rot.apply(sparse.astype(float))+org
                projected = w[(np.abs(sparse)<LOCAL).all(axis=1)&(w[:,2]>=.15)]
            else:
                good = np.ones(len(full), bool);good[marked]=False
                pc = full[good]; w = world[good];valid=(np.abs(pc)<LOCAL).all(axis=1)&(w[:,2]>=.15)
                ids = mapping_voxel_indices(w,org,RES,ORIGIN,SIZE,4.5,valid)
                projected = w[ids[valid[ids]]]
            projected = np.ascontiguousarray(projected)
            lib.step(maps[k],projected,len(projected),org)
        # Keep only maps that may be the exact decision frame or a neighbouring frame.
        i=bisect_left(desired,rt-.32)
        if i<len(desired) and desired[i]<=rt+.32:
            delta=np.zeros((24,4)); n=lib.changed(maps[0], maps[1], delta,len(delta))
            if n>len(delta):
                delta=np.zeros((n,4));assert lib.changed(maps[0],maps[1],delta,n)==n
            changes[rt] = delta[:n].round(6).tolist()
        receipts.append(rt)

    for path in sorted(DATA.glob('geometry_*.bag')):
        with rosbag.Bag(str(path)) as bag:
            for top,m,rt in bag.read_messages([FULL,SPARSE]):
                if rt.to_sec()>t0+379:break
                ready.setdefault(m.header.stamp.to_nsec(),{})[top]=(rt.to_sec(),xyz(m).copy())
                while len(ready)>4:
                    k=min(ready);process(k,ready.pop(k))
    for stamp in sorted(ready):process(stamp,ready[stamp])
    for grid in maps:lib.destroy(grid)
    assert np.all(np.diff(receipts)>0)
    for d in decisions:
        i=np.searchsorted(receipts,d['fusion'],side='right')-1
        assert 1<=i<len(receipts)-1 and 0<=d['fusion']-receipts[i]<.14
        frames=[changes[receipts[j]] for j in (i-1,i,i+1)]
        d['matched_record_t']=round(receipts[i]-t0,4);d['fusion_minus_record_ms']=round((d['fusion']-receipts[i])*1000,2)
        d['changed_cells_prev_this_next']=[len(s) for s in frames]
        d['cell_centers_and_change']=frames[1]
        d['closest_changed_xy_from_base_m']=round(min(np.linalg.norm(np.array(c[:2])-d['measured_xy']) for c in frames[1]),3) if frames[1] else None
    for d in decisions:d['fusion']=round(d['fusion']-t0,4)
    report=dict(t0=t0,run=DATA.name,method='Compare binary occupied/free across the entire native grid immediately after the mapping source preceding the per-decision snapshot fusion stamp and after its two neighbouring source frames. Real mapped points and scan-time transforms, recompute the sparse representatives for changed frames. Same observed vehicle trajectory. This compares the raw binary map, not predicted moving obstacle clouds or the full controller.',scans=len(receipts),counts=dict(totals),decisions=decisions)
    (OUT/'standby_map_result.json').write_text(json.dumps(report,indent=2)+'\n')
    for label,ds in [('early',[d for d in decisions if d['t']<300]),('late',[d for d in decisions if d['t']>300])]:
        print(label,len(ds),'identical snapshot maps',sum(not d['cell_centers_and_change'] for d in ds),'neighbouring too',sum(not any(d['changed_cells_prev_this_next']) for d in ds),'changed',[d['t'] for d in ds if d['cell_centers_and_change']])

if __name__=='__main__':replay()

"""Check whether the outside returns also have nearby occupancy in the recorded static ESDF."""
import csv
import sys
from pathlib import Path

import numpy as np
import rosbag
from scipy.ndimage import map_coordinates

out=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()/'src/mm_remani/scripts/mppi'))
from active_arm_mppi import Snapshot, SnapshotCacheMiss

bagdir=Path('experiments/online_remani_validation/results/real_test_20261129-115953')
scan={}
for r in csv.DictReader((out/'measured_clearance.csv').open()):
    if r['other_patch_x']:
        scan[round(float(r['stamp']),5)]=r
times=np.array(sorted(scan))
start=times[0]-.15
stop=times[-1]+.2
results=[]
field=None
seen=set()
for f in sorted(bagdir.glob('geometry_*.bag')):
    with rosbag.Bag(str(f)) as bag:
        if bag.get_end_time()<start-2 or bag.get_start_time()>stop+2:
            continue
        for _,wire,_ in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
            values=np.frombuffer(wire[1],'<f8',offset=12)
            try:
                field=Snapshot.decode(values,field)
            except SnapshotCacheMiss:
                continue
            h=field.header
            t=h[18]
            if t in seen or t<start or t>stop:
                continue
            j=np.argmin(abs(times-t))
            if abs(times[j]-t)>.005:
                continue
            seen.add(t)
            r=scan[times[j]]
            xyz=np.array([float(r['other_patch_'+k]) for k in 'xyz'])
            ijk=(xyz-h[8:11])/h[11]-.5
            if np.any(ijk<0) or np.any(ijk>=np.array(field.distance.shape)-1):
                continue
            d=map_coordinates(field.distance,ijk[:,None],order=1,prefilter=False,mode='nearest')[0]
            results.append(dict(goal=r['goal'],time=r['time'],source_stamp=t,
                                scan_delta_ms=round(1000*(times[j]-t),3),
                                patch_actual_gap=r['other_patch_gap'], static_esdf_at_patch_xyz=round(d,4)))
if results:
    with (out/'patch_static_map.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
print('matched scans',len(results))
for a,b in [('12:04:22','12:04:49'),('12:06:07','12:06:23')]:
    rr=[r['static_esdf_at_patch_xyz'] for r in results if a<=r['time']<b]
    print(a,b,len(rr),'distance quartiles',np.quantile(rr,[.1,.5,.9]),'within one cell',sum(d<=.05 for d in rr))

"""Re-evaluate the exact four logged collision cells with the recorded robot poses fixed."""
import csv,ctypes,json,re,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import rosbag,rospy,yaml
out=Path(__file__).resolve().parent
ws=out.parents[2];analysis=ws/'outputs/real_analysis_20261129/cloud'
record=ws/'experiments/online_remani_validation/results/real_test_20261129-115953'
sys.path[:0]=[str(ws/'src/mm_remani/scripts'),str(ws/'experiments/real_vehicle_analysis_20261125/outputs/p1_replay')]
from replay_filters import load_feedback
from velodyne_transformer import rigid_transform,cloud_xyz
removed=defaultdict(list)
for r in csv.DictReader((out/'endpoints.csv').open()):
    if r['retained_in_map']=='False':removed[float(r['source_stamp'])].append([float(r['lidar_'+a]) for a in 'xyz'])
stops=json.loads((analysis/'slow_collisions.json').read_text())
get_center=lambda row: tuple(np.round(np.fromstring(re.search(r'voxel_center=\[([^\]]+)\]',row['msg'])[1],sep=' '),4))
centers=np.array(sorted(set(map(get_center,stops))))
tf=load_feedback(sorted(record.glob('core_*.bag')))[0]
trace=ctypes.CDLL('/tmp/remani_near_cells_29.so').trace_scan
d=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
integer=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
trace.argtypes=[d,ctypes.c_int,d,d,integer,integer];trace.restype=None
start=stops[0]['t']-3.;end=stops[-1]['t']+1.;states=np.zeros((2,4),int);frames=[]
for f in sorted(record.glob('geometry_*.bag')):
    with rosbag.Bag(str(f)) as b:
        for _,m,_ in b.read_messages(['/velodyne_points'],start_time=rospy.Time.from_sec(start),end_time=rospy.Time.from_sec(end)):
            time=m.header.stamp.to_nsec()/1e9; xyz=cloud_xyz(m); rotation,sensor=rigid_transform(tf.lookup_transform_core('world','livox_frame',m.header.stamp))
            world=xyz@rotation.T+sensor; project=(world[:,2]>=.15)&(abs(xyz)<[8,8,3]).all(axis=1)
            revised=project.copy()
            for pt in removed[time]:
                ix=np.flatnonzero((xyz==pt).all(axis=1));assert len(ix)==1; revised[ix]=False
            for i,mask in enumerate((project,revised)):
                hits=np.zeros(4,'i4');passes=hits.copy()
                trace(np.ascontiguousarray(world[mask]),int(mask.sum()),sensor,centers,hits,passes)
                states[i,passes>0]=0;states[i,hits>0]=1
            frames.append([time,*states.flatten()])
frames=np.array(frames);details=[]
for stop in stops:
    fusion=float(re.search(r'fusion_stamp=([0-9.]+)',stop['msg'])[1])
    row=frames[np.searchsorted(frames[:,0],fusion,side='right')-1]
    cell=next(i for i,c in enumerate(centers) if np.array_equal(c,get_center(stop)))
    details.append(dict(time=stop['hh'], scan_stamp=row[0], cell=cell,
                        original_occupied=bool(row[1+cell]), revised_occupied=bool(row[5+cell])))
fields=np.genfromtxt(analysis/'field_at_cells.csv',names=True,delimiter=',')
comparisons=[];valid=(fields['fusion_time']>frames[0,0]+.4)&(fields['fusion_time']<=frames[-1,0])
for c in range(4):
    mask=valid & np.isfinite(fields['cell_'+str(c)])
    pred=frames[np.searchsorted(frames[:,0],fields['fusion_time'][mask],side='right')-1,1+c]
    recorded=fields['cell_'+str(c)][mask]==0
    comparisons.append(dict(cell=c, field_snapshots=len(recorded),exact=int(np.sum(recorded==pred))))
s=dict(original_stop_cells_occupied=sum(s['original_occupied'] for s in details),revised_stop_cells_occupied=sum(s['revised_occupied'] for s in details),stop_records=len(details),measured_field_checks=comparisons,details=details)
(out/'stop_cells.json').write_text(json.dumps(s,indent=2)+'\n');print({k:v for k,v in s.items() if k!='details'})

"""Replay mapping evidence on time-aligned sensor points; no ROS master or hardware."""
import csv,json,os,sys,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import rosbag, yaml
ws=Path(__file__).resolve().parents[3];from_path=os.environ.get('FILTER_SCRIPTS',str(ws/'src/mm_remani/scripts'))
sys.path[:0]=[from_path,str(ws/'experiments/real_vehicle_analysis_20261125/outputs/p1_replay')]
from velodyne_transformer import NearReturnEvidence,cloud_xyz,rigid_transform
from replay_filters import load_feedback
src=ws/'experiments/online_remani_validation/results/real_test_20261129-115953'
out=Path(os.environ.get('AUDIT_DIR',str(Path(__file__).resolve().parent)));out.mkdir(exist_ok=True,parents=True)
cloud=ws/'outputs/real_analysis_20261129/cloud'; params=yaml.safe_load((src/'meta/vehicle-live-parameters.yaml').read_text())['remani_planner_node']['grid_map']
origin=np.array([-params['map_size_x']/2,-params['map_size_y']/2,params['ground_height']]);res=params['resolution'];local=np.array([params['local_update_range_'+axis] for axis in 'xyz'])
tf=load_feedback(sorted(src.glob('core_*.bag')))[0]
counter=Counter(); hits=defaultdict(list); frames=defaultdict(list); times=[]
for r in csv.DictReader((cloud/'hit_endpoints.csv').open()):
 if r['topic']=='/velodyne_points':hits[float(r['source_time'])].append((int(r['cell']),[float(r['lidar_'+axis]) for axis in 'xyz']))
evidence=NearReturnEvidence();events=[];main=[]
for bagfile in sorted(src.glob('geometry_*.bag')):
 with rosbag.Bag(str(bagfile)) as b:
  for _,m,_ in b.read_messages(['/velodyne_points']):
   stamp=m.header.stamp.to_nsec()/1e9;xyz=cloud_xyz(m)
   rot,sensor=rigid_transform(tf.lookup_transform_core('world','livox_frame',m.header.stamp))
   world=xyz@rot.T+sensor;pr=np.all(abs(xyz)<local,axis=1)&(world[:,2]>=origin[2]+.15)
   fi=next(f for f in m.fields if f.name=='intensity')
   intensity=np.ndarray((m.width,),buffer=m.data,dtype='<f4',offset=fi.offset,strides=(m.point_step,))
   begin=time.perf_counter();keep=evidence.mapping_mask(xyz,intensity,world,sensor,res,origin,pr,stamp);times.append(1000*(time.perf_counter()-begin))
   counter['frames']+=1;counter['points']+=len(xyz);counter['removed']+=(~keep).sum();counter['changed_frames']+=int(not keep.all())
   for cell,pos in hits.get(stamp,[]):
    found=np.flatnonzero((xyz==pos).all(axis=1));assert len(found)==1
    i=int(found[0]);counter['hit_points']+=1;counter['hit_removed']+=int(not keep[i]);counter['cell'+str(cell)+'_removed']+=int(not keep[i]);counter['cell'+str(cell)+'_retained']+=int(keep[i]);frames[(stamp,cell)].append(bool(keep[i]));events.append([stamp,cell,*pos,bool(keep[i])])
summary={k:int(v) for k,v in counter.items()}
for c in range(4):
 rows=[v for (_,cell),v in frames.items() if cell==c];summary['cell'+str(c)+'_frames']=[len(rows),sum(any(v) for v in rows)]
summary['mask_runtime_ms_50_95_99_max']=[float(z) for z in np.percentile(times,[50,95,99,100])]
(out/'replay.json').write_text(json.dumps(summary,indent=2)+'\n')
with (out/'endpoints.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['source_stamp','cell','lidar_x','lidar_y','lidar_z','retained_in_map']);w.writerows(events)
print(json.dumps(summary,indent=2))

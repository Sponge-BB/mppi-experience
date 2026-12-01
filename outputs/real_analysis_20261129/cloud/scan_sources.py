"""Compare recorded obstacle evidence in its original scan coordinate frames."""
import datetime,json,sys,csv,struct,re
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import rosbag,rospy,tf2_py,yaml
WS=Path.cwd(); OUT=Path(__file__).resolve().parent
DATA=WS/'experiments/online_remani_validation/results/real_test_20261129-115953'
sys.path.insert(0,str(WS/'experiments/real_vehicle_analysis_20261125/outputs/p1_replay'))
import replay_filters as hf
sys.path.insert(0,str(WS/'src/mm_remani/scripts'))
from velodyne_transformer import cloud_xyz,rigid_transform,outside_self_spheres,front_mount_echo_indices,self_filter_padding
from mppi.active_arm_model import PiperArmModel
full,raw,snap='/velodyne_points','/livox/lidar_no_ground','/mppi/collision_snapshot'
diag=json.loads((OUT/'slow_collisions.json').read_text())
centers=np.array(sorted({tuple(np.fromstring(re.search(r'voxel_center=\[([^\]]+)\]',r['msg'])[1],sep=' ').round(4)) for r in diag}))
params=yaml.safe_load((DATA/'meta/vehicle-live-parameters.yaml').read_text())
model=PiperArmModel.from_parameters(params['remani_planner_node'])
pad=self_filter_padding(model.fixed_spheres,params['robot_self_filter'].get('fixed_padding_overrides',[]))
tf,stamps,joints=hf.load_feedback(sorted(DATA.glob('core_*.bag')))
@lru_cache(200)
def pose(ns):
 t=rospy.Time(ns//10**9,ns%10**9)
 try:return [rigid_transform(tf.lookup_transform_core('world',f,t)) for f in ('livox_frame','base_link')]
 except tf2_py.TransformException:return None
stats=defaultdict(Counter); hist=defaultdict(list); hashes={raw:{},full:{}}
cellhits=[]; maps=[]; near=[]; frames=[]; nearby=[]
for path in sorted(DATA.glob('geometry_*.bag')):
 with rosbag.Bag(str(path)) as bag:
  for topic,wire,rx in bag.read_messages([raw,full,snap],raw=True):
   if topic==snap:
    a=np.frombuffer(wire[1],'<f8',offset=12);h=a[:32]
    if h[20]!=1:continue
    d=h[5:8].astype(int); base=int(32+7*(h[12]+h[13]));idx=np.floor((centers-h[8:11])/h[11]).astype(int)
    ok=((idx>=0)&(idx<d)).all(axis=1); val=np.full(len(centers),np.nan)
    if ok.any():val[ok]=a[base+np.ravel_multi_index(idx[ok].T,d)]
    maps.append([rx.to_sec(),h[3],h[29],*val])
    continue
   m=wire[4]().deserialize(wire[1]); ns=m.header.stamp.to_nsec(); ps=pose(ns); c=stats[topic]
   c['frames']+=1;q=cloud_xyz(m).astype(float);c['points']+=len(q)
   if ps is None:c['untimed']+=1;continue
   (rot,org),(br,bp)=ps; w=q@rot.T+org;b=(w-bp)@br
   yaw=np.arctan2(br[1,0],br[0,0]);j=hf.at_scan(ns,stamps,joints)
   if j is None:c['missing_joints']+=1;continue
   spheres=model.body_spheres(j,[*bp[:2],yaw]);outside=outside_self_spheres(w,spheres,padding=pad)
   pocket=front_mount_echo_indices(q,w,br,bp)
   keep=outside.copy();keep[pocket]=False
   c['fixed_or_arm_inside_padded_model']+=int((~outside).sum());c['rear_mount_pocket']+=len(pocket)
   c['rear_mount_pocket_outside_sphere_filter']+=int(outside[pocket].sum())
   c['frames_rear_mount']+=int(bool(len(pocket)));c['frames_in_model']+=int(not outside.all())
   hashes[topic][ns]=hf.hex_digest(q[keep] if topic==raw else q)
   modeled_chassis=(abs(b[:,0])<=.2950011)&(abs(b[:,1])<=.2700011)&(b[:,2]>=-.050001)&(b[:,2]<=.016001)
   c['inside_chassis_cad_box']+=int(modeled_chassis.sum())
   rn=np.linalg.norm(q,axis=1)
   c['lidar_radius_15cm']+=int((rn<=.15).sum());c['forward_radius15cm']+=int(((rn<=.15)&(q[:,0]>0)).sum())
   c['lidar_radius_15cm_map_height']+=int(((rn<=.15)&(w[:,2]>=.15)).sum())
   for i,center in enumerate(centers):
    rows=np.flatnonzero((abs(w-center)<.025-1e-11).all(axis=1))
    for idx in rows:
     cellhits.append([topic,i,ns/1e9,*q[idx],*b[idx],*w[idx],bp[0],bp[1],yaw])
   if topic==full:
    sel=(rn<=.4)&(w[:,2]>=.15)
    if sel.any(): near.append(np.c_[np.full(int(sel.sum()),ns/1e9),q[sel],b[sel],w[sel]])
    local=(np.abs(w-np.array([1.075,-.225,.175])) <= np.array([.22,.22,.16])).all(axis=1)
    if local.any():nearby.append(np.c_[np.full(int(local.sum()),ns/1e9),w[local],q[local]])
    inband=(abs(b[:,0])<.55)&(abs(b[:,1])<.5)&(w[:,2]>=.15)&(w[:,2]<.9)
    def nearest(mask):return float(rn[mask].min()) if mask.any() else None
    frames.append([ns/1e9,*bp,yaw,int(sel.sum()),int(inband.sum()),nearest(w[:,2]>=.15)])
 print(path.name,'counts',stats[full]['points'],'cellhits',len(cellhits),flush=True)
c=sorted(set(hashes[raw])&set(hashes[full])); mism=[n for n in c if hashes[raw][n]!=hashes[full][n]]
(OUT/'scan_counts.json').write_text(json.dumps(dict(counts=stats,centers=centers.tolist(),common=len(c),hash_mismatches=len(mism),example_mismatches=mism[:5]),indent=2))
def save_csv(name,header,rows):
 with (OUT/name).open('w') as f:
  t=csv.writer(f);t.writerow(header.split());t.writerows(rows)
save_csv('hit_endpoints.csv','topic cell source_time lidar_x lidar_y lidar_z base_x base_y base_z world_x world_y world_z base_origin_x base_origin_y yaw',cellhits)
save_csv('field_at_cells.csv','receipt_time fusion_time observation_seq '+' '.join('cell_'+str(i) for i in range(len(centers))),maps)
save_csv('cloud_per_scan.csv','source_time base_x base_y base_z yaw near_lidar_map_height within_footprint_plus20cm nearest_lidar_map_height_m',frames)
np.savez_compressed(OUT/'near_source_points.npz',sensor=np.concatenate(near),world=np.concatenate(nearby) if nearby else np.empty((0,7)))

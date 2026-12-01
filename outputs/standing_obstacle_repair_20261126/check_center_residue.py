"""Read signed map, reported slow-planner link samples and observed track data."""
import csv
import json
from pathlib import Path
import re
import numpy as np
from scipy.ndimage import map_coordinates
import rosbag
from replay_stationary_margin import OUT,wire,Snapshot

def distance(snapshot,points):
    h=snapshot.header
    ij=(np.asarray(points)-h[8:11])/h[11]-.5
    return map_coordinates(snapshot.distance,ij.T,order=1,mode='constant',cval=np.nan)

def main():
    run=OUT/'release_center_1'; log=(run/'launch.log').read_text()
    pattern=r', ([\d.]+)\]: checkManiObsCollision ESDF failure: link=(\d+), pt=\[([-\d.]+), ([-\d.]+), ([-\d.]+)\], dist=([-\d.]+), safe_dist=([\d.]+)'
    events=[dict(t=float(t),link=int(i),xyz=list(map(float,(x,y,z))),dist=float(d),safe=float(s)) for t,i,x,y,z,d,s in re.findall(pattern,log)]
    anchor=np.array([2.088,-1.482,1.149]);points=[anchor]+[e['xyz'] for e in events];data=[]
    with rosbag.Bag(str(run/'planning.bag')) as bag:
        prev=None
        for _,raw,t in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
            a=wire(raw)
            if prev is None and not a[20]:continue
            prev=Snapshot.decode(a,prev);h=prev.header
            vals=distance(prev,points)
            nr=min((tree.query(anchor)[0] for _,tree in prev.groups),default=None)
            data.append((t.to_sec(),vals,nr,h[14],h[18]))
    times=np.array([r[0] for r in data]);first=lambda mask: (times[np.flatnonzero(mask)[0]] if np.any(mask) else None)
    dist=np.array([v[1][0] for v in data])
    near=np.array([v[2] if v[2] is not None else np.nan for v in data])
    record=dict(events=events,anchor=anchor.tolist(),first_observed_valid=first(np.isfinite(dist)),
                first_observed_occupied=first(dist<=0),last_observed_occupied=times[np.flatnonzero(dist<=0)[-1]],
                negative_samples_after_20=int(np.sum((dist<=0)&(times>1020.))),total_samples_after_20=int(np.sum(times>1020.)),
                anchor_by_second=[],observed_track_closest=None if np.isnan(near).all() else float(np.nanmin(near)))
    for i,e in enumerate(events):
        k=int(np.argmin(abs(times-e['t'])));ds=data[k];e['map_delta_t']=ds[0]-e['t'];e['field_ver']=int(ds[3]);e['interpolated']=ds[1][i+1]
        e['distance_to_live_person_box_m']=float(np.linalg.norm(np.maximum(abs(np.array(e['xyz'])-[1.9532508541720235,0.,.78])-[.19,.19,.78],0.))) if e['t']>=1012. else None
    for sec in (1006.,1007.5,1008.,1008.5,1009.,1010.,1012.,1016.,1020.,1030.,1040.,1050.,1055.,1060.,1080.,1100.,1120.):
        i=int(np.argmin(abs(times-sec)));rec=data[i]
        record['anchor_by_second'].append(dict(t=rec[0],map_distance_m=float(rec[1][0]) if np.isfinite(rec[1][0]) else None, field_version=int(rec[3]),nearest_tracked_point_m=rec[2],source=rec[4]))
    print(record['first_observed_occupied'],record['last_observed_occupied'],record['negative_samples_after_20'],record['total_samples_after_20'],record['anchor_by_second']);print([e for e in events if e['t']>=1055])
    (OUT/'center_release_residue.json').write_text(json.dumps(record,indent=2)+'\n')

if __name__=='__main__':main()

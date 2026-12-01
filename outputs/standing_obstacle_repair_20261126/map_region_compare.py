"""Compare recorded map values at the departed standing-test surface and current person.
Use world-grid cell centres, actor placement from that trial, and freshly observed
person points. The early occupied set is defined independently for each trial.
"""
from pathlib import Path
import sys,json
import numpy as np
import rosbag
from replay_stationary_margin import OUT,wire,Snapshot
from check_center_residue import distance

def analyze(run):
    event=json.loads((run/'obstacle_appearance.json').read_text())
    x,y,z=event['actor']['center']; appearance=1000.+event['t']
    def region(x,y,z,half):
        xs=[np.arange(np.ceil((v-q)/.05-.5),np.floor((v+q)/.05-.5)+1)*.05+.025 for v,q in zip([x,y,z],half)]
        return np.stack(np.meshgrid(*xs,indexing='ij'),axis=-1).reshape(-1,3)
    old=region(x,-1.47,1.10,[.22,.12,.26])
    now=region(x,0.,1.10,[.22,.22,.26])
    anchor=[x+.135,-1.482,1.149]
    seen=np.zeros(len(old),bool)
    keep=[]; last=None; pre=None; prev=None; first_track=None
    with rosbag.Bag(str(run/'planning.bag')) as bag:
        for _,raw,t in bag.read_messages(['/mppi/collision_snapshot'],raw=True):
            a=wire(raw);t=t.to_sec()
            if not a[20] and prev is None:continue
            prev=Snapshot.decode(a,prev)
            if t<appearance-1:continue
            if first_track is None and prev.groups:first_track=prev.header[18]
            ds=distance(prev,old);ds=ds[np.isfinite(ds)] if not np.isfinite(ds).all() else ds
            if len(ds)!=len(old):continue
            signed=ds<=1e-8
            if t<appearance:pre=int(signed.sum())
            if t<appearance+2.:
                seen |= signed
            held=t>appearance+6.
            if not held or (last is not None and t-last<2.):continue
            last=t
            sampled=np.vstack([tree.data for _,tree in prev.groups]) if prev.groups else np.zeros((0,3))
            live_dist=distance(prev,sampled) if len(sampled) else np.array([])
            live_dist=live_dist[np.isfinite(live_dist)]
            # A wall near the start is sometimes cropped out later; this
            # control is a physical wall at y=-3 in this static-map prior.
            wall=region(x,-3.,1.10,[.15,.025,.18]); wall_dist=distance(prev,wall)
            wall_dist=wall_dist[np.isfinite(wall_dist)]
            keep.append(dict(t=t,age=t-appearance,anchor=float(distance(prev,[anchor])[0]),
                             initial_mask_count=int(seen.sum()),early_cells_still_occupied=int((seen & signed).sum()),
                             current_mask_occupied=int((distance(prev,now)<=1e-8).sum()),
                             observed_points=len(live_dist),observed_points_within_5cm=int((live_dist<=.05).sum()),
                             in_crop_wall_cells=len(wall_dist),in_crop_wall_guarded=int((wall_dist<=.05).sum())))
    assert keep
    report=dict(trial=run.name,appearance=appearance,first_qualified_track=first_track,
                before_arrival_old_region_occupied=pre,total_old_region_cells=len(old),anchor=anchor,frames=keep)
    (run/'map_region_comparison.json').write_text(json.dumps(report,indent=2)+'\n');print(run.name,keep[0],keep[min(len(keep)-1,9)],keep[-1])
    return report
if __name__=='__main__':
 for name in sys.argv[1:]:analyze(OUT/name)

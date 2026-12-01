"""Recompute native predicted sphere gaps on recorded stationary frames."""
from pathlib import Path
from scipy.spatial import cKDTree
import csv,json,numpy as np,rospy,rosbag,sys
ws=Path.cwd()
def one(p):
    res=json.loads((p/'result.json').read_text())
    rows=list(csv.DictReader((p/'state.csv').open()))
    samples={}
    with rosbag.Bag(str(p/'planning.bag')) as bag:
        for t in [92.,100.,110.,117.]:
            base=min(rows,key=lambda r:abs(float(r['t'])-t))
            stamp=1000+res['start_time_s']+float(base['t'])
            for _,m,rt in bag.read_messages('/mppi/collision_snapshot',rospy.Time.from_sec(stamp),rospy.Time.from_sec(stamp+.35)):
                z=np.array(m.data);h=z[:32];n,k=map(int,h[12:14])
                if h[4]!=1 or k==0:continue
                body=z[32:32+7*n].reshape(n,7)
                points=z[32+7*n:32+7*n+7*k].reshape(k,7)
                angle=float(base['yaw']);c,s=np.cos(angle),np.sin(angle)
                xy=body[:,:2].dot([[c,s],[-s,c]])+[float(base['x']),float(base['y'])]
                bodypos=np.column_stack((xy,body[:,2]))
                gaps={}
                for dt in [max(0.,rt.to_sec()-h[18]),h[16]]:
                    tree=cKDTree(points[:,:3]+dt*points[:,3:6])
                    gap=tree.query(bodypos)[0]-body[:,3]-h[25]-h[26]*dt-.5*h[27]*dt**2
                    gaps[round(dt,3)]=[round(gap[body[:,6]==i].min(),4) for i in [0,1]]
                samples[t]=[round(float(base[q]),4) for q in ['x','y','yaw']]+[gaps];break
    return samples
if __name__=='__main__':
    d={s:one(Path(s)) for s in sys.argv[1:]}
    print(json.dumps(d,indent=2))

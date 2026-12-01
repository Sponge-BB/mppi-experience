"""Replay both proposed terminal arcs on the same frozen, measured center-run frame."""
from pathlib import Path
from scipy.spatial import cKDTree
import csv,json,math,numpy as np,rosbag,rospy,sys
def check(p):
    r=json.loads((p/'result.json').read_text())
    rows=list(csv.DictReader((p/'state.csv').open()))
    row=min(rows,key=lambda e:abs(float(e['t'])-100.))
    xy=np.array([float(row['x']),float(row['y'])])
    yaw=float(row['yaw'])
    t=1000.+r['start_time_s']+float(row['t'])
    with rosbag.Bag(str(p/'planning.bag')) as b:
        for _,m,stamp in b.read_messages('/mppi/collision_snapshot',rospy.Time.from_sec(t),rospy.Time.from_sec(t+.4)):
            z=np.asarray(m.data);h=z[:32];n,k=map(int,h[12:14])
            if h[4]==1 and k:break
        else:raise RuntimeError('no current obstacle points')
    body=z[32:32+7*n].reshape(n,7)
    cloud=z[32+7*n:32+7*(n+k)].reshape(k,7)
    tree=cKDTree(cloud[:,:3]+h[16]*cloud[:,3:6])
    margin=h[25]+h[26]*h[16]+.5*h[27]*h[16]**2
    def clearance(base,angle):
        c,s=math.cos(angle),math.sin(angle)
        world=np.column_stack((body[:,:2]@[[c,s],[-s,c]]+base,body[:,2]))
        return float(min(tree.query(world)[0]-body[:,3]-margin))
    def arc(length,fraction):
        half=(1.-fraction)*yaw/2.
        sinc=np.sinc(half/np.pi)
        return np.array([3.,0.])-length*(1.-fraction)*sinc*np.array([np.cos(half),np.sin(half)])
    out={}
    for length in [.015,.003]:
        points=np.linspace(0.,1.,65)
        bridge=min(clearance(xy+f*(arc(length,0.)-xy),yaw) for f in points)
        approach=min(clearance(arc(length,f),yaw*(1.-f)) for f in points)
        out[length]={'bridge_min_m':bridge,'curve_min_m':approach}
    return {'measured_xy':xy.tolist(),'yaw_rad':yaw,'scan_stamp':float(h[18]),'horizon_s':float(h[16]),'sphere_count':n,'gaps_at_horizon':out}
print(json.dumps(check(Path(sys.argv[1])),indent=2))

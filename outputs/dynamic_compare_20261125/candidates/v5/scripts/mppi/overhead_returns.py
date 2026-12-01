"""Confirm a new upper-arm ESDF warning against the recently measured LiDAR surface."""
import numpy as np


def cloud_xyz(message):
    columns=[]
    fields={f.name:f for f in message.fields}
    for key in ('x','y','z'):
        field=fields[key]
        if field.count!=1 or field.datatype not in (7,8):
            raise ValueError('non-floating XYZ LiDAR field')
        dtype=('>' if message.is_bigendian else '<')+('f4' if field.datatype==7 else 'f8')
        data=np.ndarray((message.height,message.width),dtype=dtype,buffer=message.data,
                        offset=field.offset,strides=(message.row_step,message.point_step))
        columns.append(data.ravel())
    xyz=np.column_stack(columns)
    return xyz[np.isfinite(xyz).all(axis=1)]


class RecentUpperReturns:
    def __init__(self):
        self.frame=None

    def update(self, stamp, points):
        if self.frame is None or stamp>self.frame[0]:
            self.frame=(float(stamp),points)

    def evidence(self, now, center, current_spheres, fixed_count):
        frame=self.frame
        if frame is None or not -.02<=now-frame[0]<=.35:
            return None
        stamp,cloud=frame
        # Conservative height support beside the arm collision point. A low surface
        # in the same column is evidence for a ground-supported object instead.
        nearby=cloud[np.sum((cloud[:,:2]-center[:2])**2,axis=1)<=.32**2]
        if len(nearby)<4:
            return None
        # Current measured robot geometry, including lidar/body/arm returns.
        # Only a small local column is compared against its 67 physical spheres.
        delta=nearby[:,None,:]-current_spheres[None,:,:3]
        external=np.all(np.sum(delta*delta,axis=2)>(current_spheres[None,:,3]+.04)**2,axis=1)
        pts=nearby[external]
        fixed=current_spheres[:fixed_count]
        top=np.max(fixed[:,2]+fixed[:,3])
        upper=pts[(pts[:,2]>top+.07)&(abs(pts[:,2]-center[2])<=.27)]
        if len(upper)<4 or np.linalg.norm(np.ptp(upper,axis=0))<.04:
            return None
        xy=np.median(upper[:,:2],axis=0)
        low=pts[(pts[:,2]>=.12)&(pts[:,2]<=top+.015)]
        low_count=int(np.sum(np.sum((low[:,:2]-xy)**2,axis=1)<=.29**2))
        if low_count>=3:
            return None
        return dict(stamp=stamp,high_points=len(upper),low_points=low_count,world_xyz=center.tolist())

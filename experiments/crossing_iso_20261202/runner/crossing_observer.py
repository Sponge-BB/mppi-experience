#!/usr/bin/python3
"""Offline crossing experiment: report measured, transverse surface translation as a planning hint."""
from collections import deque
import math
import threading

import numpy as np
import rospy
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs import point_cloud2
from sensor_msgs.msg import PointCloud2


class MovingSurfaces:
    def __init__(self):
        self.history = {}

    def observe(self, t, points, axis, base, fixed, yaw):
        side = np.array([-axis[1], axis[0]])
        basis = np.stack((axis, side)).T
        rotation = np.array([[math.cos(yaw),math.sin(yaw)],[-math.sin(yaw),math.cos(yaw)]])
        chassis = (fixed[:,:2] @ rotation) @ basis
        side_low = np.min(chassis[:,1]-fixed[:,3])-.06
        side_high = np.max(chassis[:,1]+fixed[:,3])+.06
        front = np.max(chassis[:,0]+fixed[:,3])
        body_top = np.max(fixed[:,2]+fixed[:,3])
        ahead_best, best = np.inf, None
        visible = set()
        for ident, xyz in points.items():
            xy = xyz[:,:2]
            if len(xyz)<12 or min(xyz[:,2])>body_top or max(np.ptp(xy,axis=0))>1.6:
                continue
            projected = xy @ basis
            lo, mid, hi = np.quantile(projected, [.12,.5,.88],axis=0)
            visible.add(ident)
            rows = self.history.setdefault(ident, deque(maxlen=8))
            if rows and (t<=rows[-1][0] or t-rows[-1][0]>.23):
                rows.clear()
            rows.append((t,np.array([lo,mid,hi])))
            if len(rows)<4 or t-rows[0][0]<.35:
                continue
            dt = t-rows[0][0]
            velocity = (rows[-1][1]-rows[0][1])/dt
            lateral = velocity[1,1]
            sign = math.copysign(1.,lateral)
            if (abs(lateral)<.14 or abs(lateral)>1.8 or abs(lateral)<1.55*abs(velocity[1,0])
                    or np.min(sign*velocity[:,1])<.105):
                continue
            centers = np.array([r[1][1,1] for r in rows])
            if np.mean(sign*np.diff(centers)>=-.008)<.7:
                continue
            rel = (xy-base) @ basis
            near, far = rel.min(axis=0), rel.max(axis=0)
            ahead = near[0]-front
            if ahead < .12 or ahead > 2.0 or ahead >= ahead_best:
                continue
            if sign>0:
                until_enter, until_clear = (side_low-far[1])/lateral, (side_high-near[1])/lateral
            else:
                until_enter, until_clear = (side_high-near[1])/lateral, (side_low-far[1])/lateral
            if until_enter>2.0 or until_clear<.12 or until_clear>7.:
                continue
            ahead_best = ahead
            best = (*np.median(xy,axis=0), float(until_clear))
        self.history = {k: self.history[k] for k in visible}
        return best


class ObserverNode:
    def __init__(self):
        self.lock = threading.RLock()
        self.surfaces = MovingSurfaces()
        self.axis, self.odom = None, None
        self.fixed = np.asarray(rospy.get_param('/remani_planner_node/mm/fixed_collision_spheres'))
        self.pub = rospy.Publisher('/experiment/crossing_yield_hint',PointStamped,queue_size=1)
        rospy.Subscriber('/sim/odom',Odometry,self.pose,queue_size=1)
        rospy.Subscriber('/sim/navigation_goal',PoseStamped,self.goal,queue_size=1)
        rospy.Subscriber('/dynamic_points/map_observed_surfaces',PointCloud2,self.scan,queue_size=1)

    def pose(self,msg):
        p = msg.pose.pose
        q = p.orientation
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        with self.lock:
            self.odom = (msg.header.stamp.to_sec(),np.array([p.position.x,p.position.y]),yaw)

    def goal(self,msg):
        with self.lock:
            self.surfaces.history.clear()
            self.axis = None
            if self.odom is not None:
                delta = np.array([msg.pose.position.x,msg.pose.position.y])-self.odom[1]
                length = np.linalg.norm(delta)
                if length>.25:
                    self.axis = delta/length

    def scan(self,msg):
        t = msg.header.stamp.to_sec()
        out = PointStamped()
        out.header = msg.header
        with self.lock:
            valid = (self.axis is not None and self.odom is not None and
                     abs(t-self.odom[0])<=.24 and -.03<=rospy.get_time()-t<=.25
                     and msg.header.frame_id=='world' and msg.width*msg.height<=4000)
            if valid:
                groups = {}
                for x,y,z,key in point_cloud2.read_points(msg,field_names=('x','y','z','track_id'),skip_nans=True):
                    if key>0:
                        groups.setdefault(int(key),[]).append((x,y,z))
                groups = {key:np.array(group) for key,group in groups.items()}
                result = self.surfaces.observe(t,groups,self.axis,self.odom[1],self.fixed,self.odom[2])
                if result is not None:
                    out.point.x, out.point.y, out.point.z = result
            else:
                self.surfaces.history.clear()
        self.pub.publish(out)


if __name__=='__main__':
    rospy.init_node('isolated_crossing_observer')
    node = ObserverNode()
    rospy.spin()

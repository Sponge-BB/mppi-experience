#!/usr/bin/python3
"""Render existing MPPI predictions outside the control process.

This node subscribes only while a visualization display is connected. It never
publishes goals, actuator commands, enable requests, or tracking faults.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'

import math
from pathlib import Path
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parent/'mppi'))

import numpy as np
import rospkg
import rospy
from rospy.numpy_msg import numpy_msg
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Path as RosPath
from std_msgs.msg import Bool, Float64MultiArray
from visualization_msgs.msg import Marker, MarkerArray

from active_arm_model import PiperArmModel
from dynamic_track_visualization import TrackedObstacleDisplay
from prediction_visualization import decode_prediction
from rviz_prediction_robot import PredictionRobot


def _marker(stamp, namespace, marker_id, kind, rgb, alpha=1.):
    marker = Marker()
    marker.header.frame_id = 'world'
    marker.header.stamp = rospy.Time.from_sec(float(stamp))
    marker.ns, marker.id = namespace, marker_id
    marker.type, marker.action = kind, Marker.ADD
    marker.pose.orientation.w = 1.
    marker.color.r, marker.color.g, marker.color.b = rgb
    marker.color.a = alpha
    marker.lifetime = rospy.Duration(.75)
    return marker


def _points(values):
    return [Point(*map(float, row)) for row in values]


def _base_front_xy(states, extent):
    yaw = states[..., 2]
    return states[..., :2] + extent*np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)


def candidate_markers(decoded, front_extent=0.):
    paths, valid = decoded['candidates'], decoded['valid']
    markers = []
    for flag, color, name in ((True, (.12, .65, .20), 'feasible'),
                              (False, (.88, .16, .14), 'infeasible')):
        alpha = .72
        if front_extent:
            color = (.90, .44, .04) if flag else (.71, .30, .25)
            alpha = .90 if flag else .52
        marker = _marker(decoded['stamp'], 'mppi_candidates_'+name, 0, Marker.LINE_LIST, color, alpha)
        marker.scale.x = .014 if front_extent else .012
        group = paths[valid == flag]
        if group.size and group.shape[1] > 1:
            xy = np.stack((group[:, :-1, :2], group[:, 1:, :2]), axis=2).reshape(-1, 2)
            marker.points = _points(np.c_[xy, np.full(len(xy), .025)])
            if front_extent:
                # A pivot has almost no centerline. Trace the front of the base
                # from its actual rollout yaw so that turning in place is visible.
                nose = _base_front_xy(group, front_extent)
                edges = np.stack((nose[:, :-1],nose[:, 1:]),axis=2).reshape(-1,2)
                marker.points.extend(_points(np.c_[edges,np.full(len(edges),.23)]))
        else:
            marker.action = Marker.DELETE
        markers.append(marker)
        if front_extent:
            # These endpoints remain visible when the short centre paths overlap under the base.
            ends = _marker(decoded['stamp'], marker.ns, 1, Marker.SPHERE_LIST, color, alpha)
            ends.scale.x = ends.scale.y = ends.scale.z = .031
            ends.action = marker.action
            if ends.action == Marker.ADD:
                ends.points = _points(np.c_[nose[:, -1], np.full(len(nose), .23)])
            markers.append(ends)
    return markers


def _body_markers(stamp, spheres, rgb, alpha, frame_index):
    # RViz SPHERE_LIST uses one size for all points in a marker.
    radii = np.unique(spheres[:, 3])
    for i, radius in enumerate(radii):
        marker = _marker(stamp, 'mppi_whole_body_future', frame_index*len(radii)+i,
                         Marker.SPHERE_LIST, rgb, alpha)
        marker.scale.x = marker.scale.y = marker.scale.z = float(2*radius)
        marker.points = _points(spheres[spheres[:, 3] == radius, :3])
        yield marker


def preview_pose(selected, dt, elapsed):
    """Scan one selected horizon; interpolate angles across the yaw wrap."""
    if len(selected) == 1:
        return selected[0]
    # Leave time to see the final pose before the next 2 Hz visualization packet.
    duration = min(.35, (len(selected)-1)*dt)
    progress = min(1., max(0., elapsed/duration))*(len(selected)-1)
    index = min(int(progress), len(selected)-2)
    weight = progress-index
    a, b = selected[index:index+2]
    state = (1.-weight)*a + weight*b
    yaw_delta = b[2]-a[2]
    state[2] = a[2]+weight*math.atan2(math.sin(yaw_delta), math.cos(yaw_delta))
    return state


def render_prediction(model, decoded, selected_only=False, front_extent=0.):
    """Return (MarkerArray, base Path, arm Marker), without ROS publication.

    Candidate states and validity come directly from the controller. Only the
    selected trajectory's FK is evaluated here, for display; no collision or
    optimization is rerun. Sphere radii are physical model radii.
    """
    stamp = decoded['stamp']
    candidates, valid = decoded['candidates'], decoded['valid']
    selected = decoded['selected']
    status = int(decoded['status'])
    rgb = {1: (0., .65, .85), 0: (1., .35, .05), 2: (.65, .25, .8)}[status]
    markers = MarkerArray()
    if not selected_only:
        clear = _marker(stamp, 'mppi_prediction', 0, Marker.LINE_LIST, rgb)
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

    path = RosPath()
    path.header.frame_id = 'world'
    path.header.stamp = rospy.Time.from_sec(float(stamp))
    arm_color = (.83, .02, .55) if selected_only else rgb
    arm = _marker(stamp, 'mppi_arm', 0, Marker.LINE_STRIP, arm_color)
    arm.scale.x = .030 if selected_only else .016
    if len(selected):
        for row in selected:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x, pose.pose.position.y = map(float, row[:2])
            pose.pose.position.z = .035
            pose.pose.orientation.z = math.sin(float(row[2])/2)
            pose.pose.orientation.w = math.cos(float(row[2])/2)
            path.poses.append(pose)
        spheres = model.body_spheres_batch(selected[:, 5:11], selected[:, :3])
        arm.points = _points(spheres[:, -4, :3])
        base_color = (.25, .12, .78) if selected_only else rgb
        if front_extent:
            base_color = (0., .57, .31)
        chosen = _marker(stamp, 'mppi_selected_base', 0, Marker.LINE_STRIP, base_color)
        chosen.scale.x = .035
        chosen.points = [p.pose.position for p in path.poses]
        markers.markers.append(chosen)
        if selected_only:
            tip = _marker(stamp, 'mppi_arm_endpoint', 0, Marker.SPHERE, arm_color)
            tip.pose.position = arm.points[-1]
            tip.scale.x = tip.scale.y = tip.scale.z = .055
            markers.markers.extend([arm, tip])
            heading = _marker(stamp, 'mppi_base_heading', 0, Marker.ARROW, base_color)
            if front_extent:
                front = _marker(stamp, 'mppi_selected_front', 0, Marker.LINE_STRIP, base_color)
                front.scale.x = .029
                front.points = _points(np.c_[_base_front_xy(selected, front_extent), np.full(len(selected), .25)])
                markers.markers.append(front)
                heading.pose.orientation = path.poses[-1].pose.orientation
                heading.pose.position = front.points[-1]
                heading.scale.x, heading.scale.y, heading.scale.z = .14, .030, .055
            else:
                heading.pose = path.poses[-1].pose
                heading.scale.x, heading.scale.y, heading.scale.z = .48, .035, .060
            markers.markers.append(heading)
    else:
        arm.action = Marker.DELETE

    if selected_only:
        return markers, path, arm

    markers.markers.extend(candidate_markers(decoded))

    if len(selected):
        indices = np.unique(np.linspace(0, len(selected)-1,
                                       min(4, len(selected))).round().astype(int))
        for ghost_id, index in enumerate(indices):
            alpha = .26-.16*ghost_id/max(1, len(indices)-1)
            markers.markers.extend(_body_markers(stamp, spheres[index], rgb, alpha, ghost_id))

    annotation = _marker(stamp, 'mppi_prediction_info', 0,
                         Marker.TEXT_VIEW_FACING, (.15, .15, .15))
    annotation.scale.z = .07
    anchor = selected[0, :2] if len(selected) else (
        candidates[0, 0, :2] if len(candidates) else np.zeros(2))
    annotation.pose.position.x, annotation.pose.position.y = map(float, anchor)
    annotation.pose.position.z = 1.35
    steps = candidates.shape[1] if len(candidates) else len(selected)
    horizon = max(0, steps-1)*decoded['dt']
    label = {1: 'FIRST COMMAND DELIVERED', 0: 'REJECTED (not delivered)',
             2: 'CANDIDATE ONLY'}[status]
    annotation.text = ('MPPI %s | future prediction %.2f s\n'
                       'green: feasible; red: infeasible | validity includes braking'
                       % (label, horizon))
    markers.markers.append(annotation)
    return markers, path, arm


class PredictionVisualizer:
    route_overlay_pub = None
    search_pub = None
    search_front_extent = 0.

    def __init__(self):
        packages = rospkg.RosPack()
        model_file = Path(packages.get_path('my_description'))/'robot/mm.urdf'
        proxy_file = Path(packages.get_path('mm_remani'))/'config/mppi_shoulder_wrist_proxy.json'
        # Existing real RViz uses a Marker display on global_traj. RViz also
        # listens to its companion MarkerArray; use only our own namespaces.
        route_overlay = rospy.get_param('~show_on_planner_route', False)
        show_obstacles = rospy.get_param('~show_obstacle_boxes', False)
        self.delivered_only = route_overlay or rospy.get_param('~delivered_only', False)
        self.model = PiperArmModel.from_parameters(
            rospy.get_param('/remani_planner_node'), model_file, proxy_file)
        self.preview_robot = None
        if self.delivered_only and not route_overlay:
            self.preview_robot = PredictionRobot(
                self.model, rospy.get_param('/dynamic_rviz_simulator/base_z', .115))
        self.preview_data = None
        self.preview_geometry = None
        self.marker_pub = rospy.Publisher('/mppi/prediction_markers', MarkerArray, queue_size=1)
        self.path_pub = rospy.Publisher('/mppi/predicted_base', RosPath, queue_size=1)
        self.arm_pub = rospy.Publisher('/mppi/predicted_arm', Marker, queue_size=1)
        self.search_sub = None
        if rospy.get_param('~show_candidate_search', False):
            self.search_pub = rospy.Publisher('/mppi/search_markers', MarkerArray, queue_size=1)
            base = self.model.fixed_spheres
            self.search_front_extent = float(np.max(base[:,0]+base[:,3]))
        if route_overlay or show_obstacles:
            shared_route = rospy.Publisher('/remani_planner_node/global_traj_array', MarkerArray, queue_size=4)
            if route_overlay:
                self.route_overlay_pub = shared_route
            if show_obstacles:
                self.obstacle_display = TrackedObstacleDisplay(
                    shared_route, rospy.get_param('/remani_planner_node/dynamic_point_flow'))
        self.lock = threading.Lock()
        self.latest = None
        self.subscriber = None
        self.visible = False
        active_topic = rospy.get_param('~active_topic', '')
        self.active_since = None if active_topic else 0.
        if active_topic:
            self.active_sub = rospy.Subscriber(active_topic, Bool, self.set_active, queue_size=1)
        if route_overlay:
            period = 1./float(rospy.get_param('/whole_body_mppi/rate_hz', 20./3.))
        else:
            period = 1./15 if self.preview_robot is not None else .5
        self.timer = rospy.Timer(rospy.Duration(period), self.tick)

    def set_active(self, message):
        with self.lock:
            self.active_since = rospy.get_time() if message.data else None
            self.latest = None

    def receive(self, message):
        # Numerical message storage is bounded by TCPROS queue_size=1. Parsing,
        # FK and Marker construction happen only in this independent process.
        with self.lock:
            self.latest = message.data

    def receive_search(self, message):
        try:
            batch = decode_prediction(message.data)
            age = rospy.get_time()-batch['stamp']
            if self.active_since is None or batch['stamp'] < self.active_since or not -.05 <= age < .75:
                return
            markers = candidate_markers(batch, self.search_front_extent)
            for marker in markers:
                marker.lifetime = rospy.Duration.from_sec(.75-max(age, 0.))
            self.search_pub.publish(MarkerArray(markers=markers))
        except (ValueError, IndexError, FloatingPointError) as exc:
            rospy.logwarn_throttle(5., 'Ignoring invalid MPPI search geometry: %s', exc)

    def clear(self):
        if self.route_overlay_pub is not None and self.visible and self.preview_geometry:
            stamp = rospy.Time.now()
            deletions = []
            for previous in self.preview_geometry[0].markers:
                marker = Marker(ns=previous.ns, id=previous.id, action=Marker.DELETE)
                marker.header.frame_id, marker.header.stamp = 'world', stamp
                deletions.append(marker)
            self.route_overlay_pub.publish(MarkerArray(markers=deletions))
        self.preview_data = None
        self.preview_geometry = None
        if not self.visible:
            return
        path = RosPath()
        path.header.frame_id = 'world'
        path.header.stamp = rospy.Time.now()
        marker = _marker(path.header.stamp.to_sec(), 'mppi_arm', 0,
                         Marker.LINE_STRIP, (0., 0., 0.))
        marker.action = Marker.DELETE
        clear = _marker(path.header.stamp.to_sec(), 'mppi_prediction', 0,
                        Marker.LINE_LIST, (0., 0., 0.))
        clear.action = Marker.DELETEALL
        self.path_pub.publish(path)
        self.arm_pub.publish(marker)
        self.marker_pub.publish(MarkerArray(markers=[clear]))
        self.visible = False

    def tick(self, _event):
        if self.search_pub is not None:
            search_wanted = self.active_since is not None and self.search_pub.get_num_connections() > 0
            if search_wanted and self.search_sub is None:
                self.search_sub = rospy.Subscriber('/mppi/search_rollouts', numpy_msg(Float64MultiArray),
                                                   self.receive_search, queue_size=1, buff_size=256*1024)
            elif not search_wanted and self.search_sub is not None:
                self.search_sub.unregister()
                self.search_sub = None
        displays = (self.marker_pub, self.path_pub, self.arm_pub, self.route_overlay_pub)
        wanted = self.active_since is not None and any(
            pub is not None and pub.get_num_connections() for pub in displays)
        if not wanted:
            if self.subscriber is not None:
                self.subscriber.unregister()
                self.subscriber = None
            with self.lock:
                self.latest = None
            self.clear()
            return
        if self.subscriber is None:
            self.subscriber = rospy.Subscriber(
                '/mppi/prediction_rollouts', numpy_msg(Float64MultiArray),
                self.receive, queue_size=1, buff_size=256*1024)
        with self.lock:
            data = self.latest
            active_since = self.active_since
        if data is None or active_since is None:
            self.clear()
            return
        try:
            prediction = decode_prediction(data)
            now = rospy.get_time()
            age = now-prediction['stamp']
            route_overlay = self.route_overlay_pub is not None
            max_age = .4 if route_overlay else .8
            if age < -.05 or age >= max_age or prediction['stamp'] < active_since:
                self.clear()
                return
            if self.delivered_only and (prediction['status'] != 1 or not len(prediction['selected'])):
                self.clear()
                return
            if self.delivered_only:
                if route_overlay and data is self.preview_data:
                    return
                if data is not self.preview_data:
                    self.preview_geometry = render_prediction(
                        self.model, prediction, True, self.search_front_extent if route_overlay else 0.)
                    self.preview_started = now
                    self.preview_data = data
                trails, path, arm = self.preview_geometry
                markers = trails
                if route_overlay:
                    # RViz times markers out even if this node or its link stops.
                    for marker in markers.markers:
                        marker.lifetime = rospy.Duration.from_sec(max_age - max(0., age))
                if self.preview_robot is not None and self.marker_pub.get_num_connections():
                    state = preview_pose(prediction['selected'], prediction['dt'], now-self.preview_started)
                    meshes = self.preview_robot.markers(state, path.header.stamp)
                    markers = MarkerArray(markers=trails.markers + meshes)
            else:
                markers, path, arm = render_prediction(self.model, prediction)
        except (ValueError, IndexError, FloatingPointError) as exc:
            rospy.logwarn_throttle(5., 'Ignoring invalid MPPI visualization: %s', exc)
            self.clear()
            return
        if self.marker_pub.get_num_connections():
            self.marker_pub.publish(markers)
        if self.route_overlay_pub is not None and self.route_overlay_pub.get_num_connections():
            self.route_overlay_pub.publish(markers)
        if self.path_pub.get_num_connections():
            self.path_pub.publish(path)
        if self.arm_pub.get_num_connections():
            self.arm_pub.publish(arm)
        self.visible = True


if __name__ == '__main__':
    rospy.init_node('mppi_prediction_visualizer')
    PredictionVisualizer()
    rospy.spin()

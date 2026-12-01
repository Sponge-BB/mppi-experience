#!/usr/bin/python3
"""Live REMANI/MPPI numeric plant with measured-cloud RViz scenarios."""
from copy import deepcopy
import csv
import json
import math
import time
from urllib.parse import urlparse

import numpy as np
import rosgraph
import rospy
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Path
from rosgraph_msgs.msg import Clock
from sensor_msgs import point_cloud2
from std_msgs.msg import Bool, Header, String
from visualization_msgs.msg import Marker, MarkerArray

from standby_simulator import StandbySimulator, STEP, MEASUREMENT_DELAY, COMMAND_WATCHDOG
from dynamic_rviz_scene import SceneTimeline, actors_in, box_gaps, sensed_cloud, arm_box_witness


class DynamicRvizSimulator(StandbySimulator):
    def __init__(self):
        requested_scene = rospy.get_param('~scene', 'arm_box')
        # Reuse the existing plant/feedback/TF initializer; its legacy scene
        # enum is private to its old scenario runner. Restore our own parameter.
        rospy.set_param('~scene', 'empty')
        try:
            super().__init__()
        finally:
            rospy.set_param('~scene', requested_scene)
        self.scene = requested_scene
        self.timeline = SceneTimeline(self.scene)
        self.group = rospy.get_param('~group', 'mppi_arm')
        self.wait_for_viewer = rospy.get_param('~wait_for_viewer', False)
        self.streams[1].close()
        self.streams[1] = (self.out/'obstacles.csv').open('w', buffering=1)
        self.obstacle_csv = csv.writer(self.streams[1])
        self.obstacle_csv.writerow(['t', 'id', 'x', 'y', 'z', 'size_x', 'size_y', 'size_z', 'vx', 'vy', 'vz'])
        self.events = (self.out/'scene_events.jsonl').open('w', buffering=1)
        self.obstacle_pub = rospy.Publisher('/sim/obstacle_marker', Marker, queue_size=4, latch=True)
        self.visible_marker_ids = set()
        self.status_pub = rospy.Publisher('/sim/scene_status', String, queue_size=1, latch=True)
        self.path_pub = rospy.Publisher('/sim/measured_path', Path, queue_size=1)
        self.spheres_pub = rospy.Publisher('/sim/collision_spheres', MarkerArray, queue_size=1)
        self.goal_received = None
        self.goal_reached = False
        self.goal_settled = 0.
        self.actor = None
        self.failure = None
        self.frozen_actor = None
        self.base_box_gap = self.arm_box_gap = float('inf')
        self.min_base_box_gap = self.min_arm_box_gap = float('inf')
        self.path = Path(header=Header(frame_id='world'))
        self.phase = 'initializing'
        self.goal_sub = rospy.Subscriber('/move_base_simple/goal', PoseStamped, self.on_goal, queue_size=1)

    def on_goal(self, message):
        if message.header.frame_id.strip('/') not in ('world', 'map', 'odom'):
            return
        q = message.pose.orientation
        values = np.array([message.pose.position.x, message.pose.position.y,
                           math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))])
        if not np.isfinite(values).all():
            return
        with self.lock:
            self.goal = values
            self.goal_received = self.t
            self.goal_reached = False
            self.goal_settled = 0.

    def audit_dynamic(self, elapsed, actor, ddq):
        z = self.plant.state
        spheres = self.model.body_spheres(z[5:11], z[:3])
        wall_gap = float(np.min(np.minimum(self.arena[0]-np.abs(spheres[:, 0]),
            self.arena[1]-np.abs(spheres[:, 1]))-spheres[:, 3]))
        boxes = actors_in(actor)
        per_box = [box_gaps(spheres, box) for box in boxes]
        gaps = np.minimum.reduce(per_box) if boxes else np.full(len(spheres), np.inf)
        n_fixed = len(self.model.fixed_spheres)
        self.base_box_gap, self.arm_box_gap = float(gaps[:n_fixed].min()), float(gaps[n_fixed:].min())
        self.min_base_box_gap = min(self.min_base_box_gap, self.base_box_gap)
        self.min_arm_box_gap = min(self.min_arm_box_gap, self.arm_box_gap)
        external = min(wall_gap, float(gaps.min()))
        check = self.model.check(z[5:11], z[11:17], ddq)
        configuration = min(check['min_self_gap'], check['min_base_arm_gap'], check['min_ground_gap'])
        self.minimum_external = min(self.minimum_external, external)
        self.minimum_configuration = min(self.minimum_configuration, configuration)
        rates_ok = np.all(np.abs(z[11:17]) <= self.plant.vmax+1e-10) and np.all(np.abs(ddq) <= self.plant.amax+1e-10)
        if external < 0. or not check['valid'] or not rates_ok:
            reason = 'collision' if external < 0. or configuration < -1e-10 else 'joint_limit_violation'
            if self.first_violation is None:
                self.first_violation = dict(t=elapsed, reason=reason, external_gap_m=external,
                    geometry=check, state=z.tolist(), actor=actor)
                if boxes:
                    self.first_violation['box_gaps_m'] = {str(box['id']): dict(
                        base=float(g[:n_fixed].min()), arm=float(g[n_fixed:].min()))
                        for box, g in zip(boxes, per_box)}
            return external, configuration, reason
        return external, configuration, None

    def record_dynamic(self, elapsed, actor, external, configuration, command):
        # Parent writes its obsolete cylinder row only for a non-None actor.
        super().record(elapsed, None, external, configuration, command)
        for box in actors_in(actor):
            self.obstacle_csv.writerow([elapsed, box['id'], *box['center'], *box['size'], *box['velocity']])

    def publish_view(self, stamp):
        boxes = actors_in(self.actor)
        active_ids = {box['id']-1 for box in boxes}
        header = Header(stamp=stamp, frame_id='world')
        ns = 'simulation_truth_obstacle'
        # The RViz display can stay open across episodes and retain old IDs.
        if not boxes:
            self.obstacle_pub.publish(Marker(header=header, ns=ns, action=Marker.DELETEALL))
        else:
            for ident in self.visible_marker_ids-active_ids:
                self.obstacle_pub.publish(Marker(header=header, ns=ns, id=ident, action=Marker.DELETE))
        colors = [(.95,.28,.05), (.20,.72,.43), (.55,.32,.94)]
        for box in boxes:
            ident = box['id']-1
            marker = Marker(header=header, ns=ns, id=ident, type=Marker.CUBE, action=Marker.ADD)
            marker.pose.orientation.w = 1.
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = box['center']
            marker.scale.x, marker.scale.y, marker.scale.z = box['size']
            marker.color.r, marker.color.g, marker.color.b = colors[ident]
            marker.color.a = .8
            self.obstacle_pub.publish(marker)
        self.visible_marker_ids = active_ids
        z = self.plant.state
        pose = PoseStamped(header=Header(stamp=stamp, frame_id='world'))
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = z[0], z[1], .025
        pose.pose.orientation.w = 1.
        self.path.poses.append(pose)
        if len(self.path.poses) > 2000:
            self.path.poses = self.path.poses[::2]
        self.path.header.stamp = stamp
        self.path_pub.publish(self.path)
        spheres = self.model.body_spheres(z[5:11], z[:3])
        markers = []
        for index, radius in enumerate(np.unique(spheres[:, 3])):
            sphere = Marker(header=Header(stamp=stamp, frame_id='world'),
                ns='measured_physical_spheres', id=index, type=Marker.SPHERE_LIST, action=Marker.ADD)
            sphere.pose.orientation.w = 1.
            sphere.scale.x = sphere.scale.y = sphere.scale.z = float(2*radius)
            sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = .12, .45, .95, .27
            sphere.points = [Point(*map(float, p)) for p in spheres[spheres[:, 3] == radius, :3]]
            markers.append(sphere)
        self.spheres_pub.publish(MarkerArray(markers=markers))
        with self.lock:
            goal = self.goal.copy()
        error = float(np.linalg.norm(z[:2]-goal[:2])) if len(goal) else None
        status = dict(scene=self.scene, group=self.group, phase=self.phase, sim_time_s=self.t,
            start_time_s=self.start_time,
            motion_anchor_s=self.timeline.motion_anchor, forward_distance_m=self.timeline.forward_distance,
            actor=self.actor, goal=goal.tolist(), goal_position_error_m=error,
            goal_reached=self.goal_reached, collision=self.failure == 'collision', failure=self.failure,
            sensor_model=self.sensor_model, base_box_gap_m=self.finite(self.base_box_gap),
            arm_box_gap_m=self.finite(self.arm_box_gap))
        self.status_pub.publish(String(data=json.dumps(status, allow_nan=False)))

    @staticmethod
    def finite(value):
        return float(value) if math.isfinite(value) else None

    def run(self):
        wall_start = time.monotonic()
        tick, reason, error = 0, 'shutdown', None
        self.active.publish(Bool(False))
        self.gripper.publish(Bool(False))
        try:
            while not rospy.is_shutdown():
                with self.lock:
                    if self.start_time is None and self.start_requested:
                        self.start_time = self.t
                        self.base_stamp = self.joint_stamp = -1e9
                        self.active.publish(Bool(True))
                command, q_target = self.targets()
                if self.failure:
                    # Freeze this numerical episode after a physical violation;
                    # keep clock, sensing and rendering alive for inspection.
                    self.plant.state[3:5] = 0.
                    self.plant.state[11:17] = 0.
                    command, ddq = np.zeros(2), np.zeros(6)
                else:
                    ddq = self.plant.step(command, q_target)
                tick += 1
                self.t = tick*STEP
                elapsed = -1. if self.start_time is None else self.t-self.start_time
                self.timeline.update_motion(self.plant.state, self.t, self.goal_received is not None)
                if self.failure:
                    self.actor = deepcopy(self.frozen_actor)
                elif tick % 20 == 0:
                    if self.timeline.activate(self.model, self.plant.state, self.t):
                        event = dict(t=self.t, kind='obstacle_appearance', actor=self.timeline.actor_at(self.t, self.arena),
                            placement=self.timeline.placement, motion_anchor_s=self.timeline.motion_anchor)
                        if self.scene in ('arm_box', 'arm_head_on'):
                            event['geometry_witness'] = arm_box_witness(self.model, self.plant.state, event['actor'])
                        self.events.write(json.dumps(event, allow_nan=False)+'\n')
                        (self.out/'obstacle_appearance.json').write_text(json.dumps(event, indent=2)+'\n')
                    self.actor = self.timeline.actor_at(self.t, self.arena)
                elif self.timeline.appearance_time is not None:
                    self.actor = self.timeline.actor_at(self.t, self.arena)
                stamp = rospy.Time.from_sec(1000.+self.t)
                self.clock.publish(Clock(stamp))
                self.measurements.append((self.t, self.plant.state.copy(), deepcopy(self.actor)))
                measurement_ready = len(self.measurements) == self.measurements.maxlen
                measured_t, measured_z, measured_actor = self.measurements[0]
                measured_stamp = rospy.Time.from_sec(1000.+measured_t)
                if measurement_ready and tick % 2 == 0:
                    self.publish_state(measured_stamp, measured_z)
                if measurement_ready and tick % 20 == 0:
                    if not self.static_sent:
                        self.static_cloud.publish(point_cloud2.create_cloud_xyz32(
                            Header(stamp=measured_stamp, frame_id='world'), self.static_points))
                        self.static_sent = True
                    cloud, visibility = sensed_cloud(self.static_points, measured_actor, measured_z,
                        self.lidar_offset, self.base_z, self.sensor_model, self.base_from_lidar)
                    visibility.update(t=measured_t, stamp_ros_s=1000.+measured_t)
                    if self.visibility_csv is None:
                        self.visibility_csv = csv.DictWriter(self.streams[2], fieldnames=list(visibility))
                        self.visibility_csv.writeheader()
                    self.visibility_csv.writerow(visibility)
                    self.cloud.publish(point_cloud2.create_cloud_xyz32(
                        Header(stamp=measured_stamp, frame_id='livox_frame'), cloud))
                external, configuration, failure = self.audit_dynamic(elapsed, self.actor, ddq)
                if failure and self.failure is None:
                    self.failure, self.frozen_actor = failure, deepcopy(self.actor)
                    self.events.write(json.dumps(dict(t=self.t, kind=failure,
                        first_violation=self.first_violation), allow_nan=False)+'\n')
                with self.lock:
                    goal = self.goal.copy()
                    if self.goal_received is not None and len(goal):
                        z = self.plant.state
                        yaw_error = abs(math.atan2(math.sin(z[2]-goal[2]), math.cos(z[2]-goal[2])))
                        arrived = np.linalg.norm(z[:2]-goal[:2]) < .10 and yaw_error < .15 and abs(z[3]) < .03
                        self.goal_settled = self.goal_settled+STEP if arrived else 0.
                        self.goal_reached = self.goal_reached or self.goal_settled > .5
                self.phase = ('collision_hold' if self.failure else 'waiting_start' if self.start_time is None
                    else 'goal_reached' if self.goal_reached else 'obstacle_active' if self.actor is not None
                    else 'moving_before_obstacle' if self.timeline.motion_anchor is not None
                    else 'waiting_motion' if self.goal_received is not None else 'ready_for_goal')
                if self.start_time is not None and tick % 10 == 0:
                    self.record_dynamic(elapsed, self.actor, external, configuration, command)
                if tick % 40 == 0:
                    self.publish_view(stamp)
                if self.start_time is not None and not self.unlimited and elapsed >= self.duration:
                    reason = self.failure or 'completed'
                    break
                if self.start_time is None and not self.wait_for_viewer and time.monotonic()-wall_start > self.ready_timeout:
                    reason = 'readiness_timeout'
                    break
                time.sleep(max(0., wall_start+self.t/self.factor-time.monotonic()))
        except Exception as exc:
            reason, error = 'error', type(exc).__name__+': '+str(exc)
            raise
        finally:
            self.active.publish(Bool(False))
            self.events.close()
            for stream in self.streams:
                stream.close()
            z = self.plant.state
            result = dict(reason=self.failure or reason, error=error, scene=self.scene, group=self.group,
                completed=reason == 'completed' and self.failure is None,
                goal_reached=self.goal_reached, goal_position_error_m=self.finite(np.linalg.norm(z[:2]-self.goal[:2]))
                    if len(self.goal) else None,
                collision_physical=self.failure == 'collision', first_violation=self.first_violation,
                elapsed_s=None if self.start_time is None else self.t-self.start_time,
                start_time_s=self.start_time,
                simulated_s=self.t, wall_s=time.monotonic()-wall_start, samples=self.samples,
                integration_step_s=STEP, measurement_delay_s=MEASUREMENT_DELAY,
                command_watchdog_s=COMMAND_WATCHDOG, sensor_model=self.sensor_model,
                base_to_lidar_xyz_m=self.lidar_offset.tolist(), base_to_lidar_rpy_deg=self.lidar_rpy_deg.tolist(),
                lidar_ground_z_m=self.base_z+float(self.lidar_offset[2]),
                motion_anchor_s=self.timeline.motion_anchor, appearance_time_s=self.timeline.appearance_time,
                final_state=z.tolist(), commands=self.command_counts, physical_base_locked=False,
                base_path_length_m=self.base_path, max_base_displacement_m=self.max_base_displacement,
                max_arm_change_deg=math.degrees(self.max_arm),
                min_external_gap_m=self.finite(self.minimum_external),
                min_configuration_gap_m=self.finite(self.minimum_configuration),
                min_base_box_gap_m=self.finite(self.min_base_box_gap), min_arm_box_gap_m=self.finite(self.min_arm_box_gap),
                scope='real algorithm closed loop; numerical lagged position-servo plant; AABB/sphere audit; no hardware certification')
            (self.out/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    master = urlparse(rosgraph.get_master_uri())
    if master.hostname not in ('localhost', '127.0.0.1', '::1') or master.port != 11466:
        raise RuntimeError('simulation requires isolated local master port 11466')
    rospy.init_node('dynamic_rviz_simulator')
    if rospy.get_param('/use_sim_time', False) is not True:
        raise RuntimeError('simulation requires /use_sim_time')
    DynamicRvizSimulator().run()

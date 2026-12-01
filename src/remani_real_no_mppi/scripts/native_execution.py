#!/usr/bin/python3
"""Deliver measured, bounded native REMANI references to the existing hardware drivers."""
import math
import threading
from collections import deque
from xml.etree import ElementTree

import rospy
import yaml
from control_msgs.msg import JointTrajectoryControllerState
from geometry_msgs.msg import PoseStamped, Twist, Vector3Stamped
from piper_msgs.msg import PiperExecutionState
from quadrotor_msgs.msg import PolynomialTraj
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import Float64, String
from visualization_msgs.msg import Marker


JOINTS = tuple('joint%d' % i for i in range(1, 7))
ARM_PERIOD = .15


def fresh(stamp, now, limit):
    return stamp > 0 and 0 <= now - stamp < limit


def clamp(value, low, high):
    return min(high, max(low, value))


class NativeExecution:
    def __init__(self):
        self.lock = threading.RLock()
        self.feedback_age = rospy.get_param('~joint_feedback_max_age', .20)
        self.observation_age = rospy.get_param('/remani_planner_node/dynamic_point_flow/max_age', .40)
        with open(rospy.get_param('~limits_file'), encoding='utf-8') as stream:
            caps = yaml.safe_load(stream)
        self.max_velocity = caps['arm_velocity']
        self.max_acceleration = caps['arm_acceleration']
        self.base_limits = caps['base_limits']
        urdf = ElementTree.fromstring(rospy.get_param('/robot_description'))
        self.bounds = []
        for name in JOINTS:
            limit = urdf.find("joint[@name='%s']/limit" % name)
            self.bounds.append((float(limit.get('lower')), float(limit.get('upper'))))
        self.bounds[-1] = (max(-.35, self.bounds[-1][0]), min(.35, self.bounds[-1][1]))
        self.boundary = rospy.get_time()
        self.goal_xy = None
        self.goal_id = 0
        self.goal_msg = None
        self.awaiting_goal = deque()
        self.older_pending = None
        self.latest_pending = 0
        self.marker_stamp = 0.
        self.request_time = self.accepted_time = self.add_start = 0.
        self.progress = self.feedback = self.reference = self.authority = self.base = None
        self.stop_latched = False
        self.speed_limit = None
        self.observation_stamp = self.first_hold = self.last_arm_send = 0.
        self.last_arm_source = rospy.Time(0)
        self.last_base = (0., 0.)
        self.last_arm_velocity = [0.] * 6
        self.base_pub = self.arm_pub = None
        self.last_status = None
        self.status_pub = rospy.Publisher('~status', String, queue_size=2, latch=True)
        self.goal_pub = rospy.Publisher('/native_tracking/planner_goal', PoseStamped, queue_size=1)
        if rospy.get_param('~execute', True):
            outputs = {rospy.resolve_name('/cmd_vel'), rospy.resolve_name('/joint_ctrl_single')}
            code, reason, graph = rospy.get_master().getSystemState()
            if code != 1:
                raise RuntimeError('Cannot verify actuator command ownership: ' + reason)
            for topic, nodes in graph[0]:
                if topic in outputs and any(node != rospy.get_name() for node in nodes):
                    raise RuntimeError('Stop the existing publisher of %s before switching controllers: %s' %
                                       (topic, ', '.join(nodes)))
            self.base_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
            self.arm_pub = rospy.Publisher('/joint_ctrl_single', JointState, queue_size=1)
            for topic in outputs:
                rospy.Subscriber(topic, rospy.AnyMsg, self.owner_cb, queue_size=1)
        else:
            self.status('hardware_disabled')
        rospy.Subscriber('/native_tracking/base_velocity', Twist, self.base_cb, queue_size=1)
        rospy.Subscriber('/mm_controller_node/joint_cmd', JointTrajectoryControllerState, self.reference_cb, queue_size=1)
        rospy.Subscriber('/mm/joint_states', JointState, self.feedback_cb, queue_size=1)
        rospy.Subscriber('/mm_controller_node/trajectory_progress', Vector3Stamped, self.progress_cb, queue_size=1)
        rospy.Subscriber('/move_base_simple/goal', PoseStamped, self.goal_cb, queue_size=1)
        rospy.Subscriber('/remani_planner_node/goal_point', Marker, self.accepted_cb, queue_size=5)
        rospy.Subscriber('/planning/trajectory', PolynomialTraj, self.trajectory_cb, queue_size=20)
        rospy.Subscriber('/planning/safety_speed_limit', Float64, self.speed_cb, queue_size=1)
        rospy.Subscriber('/dynamic_points', PointCloud2, self.observation_cb, queue_size=1)
        rospy.Subscriber('/piper_execution_state', PiperExecutionState, self.authority_cb, queue_size=1)
        rospy.on_shutdown(self.stop)
        self.timer = rospy.Timer(rospy.Duration(.02), self.tick)

    def owner_cb(self, msg):
        caller = msg._connection_header.get('callerid')
        if caller and caller != rospy.get_name():
            rospy.logerr('Another actuator publisher connected: %s. Stop the previous experiment before switching.', caller)
            rospy.signal_shutdown('Competing actuator command publisher')

    def status(self, reason):
        if reason != self.last_status:
            self.last_status = reason
            self.status_pub.publish(String(data=reason))

    def speed_cb(self, msg):
        with self.lock:
            self.speed_limit = None if msg.data < 0 else (msg.data if math.isfinite(msg.data) else 0.)
            if self.speed_limit is not None and self.speed_limit <= .001:
                self.stop()

    def stop(self):
        with self.lock:
            self.last_base = (0., 0.)
            if self.base_pub is not None:
                self.base_pub.publish(Twist())

    def reset_route(self, stamp):
        self.boundary = max(stamp, self.boundary)
        self.add_start = 0.
        self.progress = self.base = self.reference = None
        self.last_arm_velocity = [0.] * 6
        self.stop()

    def goal_cb(self, msg):
        with self.lock:
            # The planner receives this goal only after the previous references
            # have been invalidated. Both timing barriers use the NUC clock.
            self.goal_xy = msg.pose.position.x, msg.pose.position.y
            if self.older_pending is not None:
                self.older_pending += self.latest_pending
                self.latest_pending = 0
            self.goal_id += 1
            self.goal_msg = msg
            self.request_time = rospy.get_time()
            self.accepted_time = 0.
            self.reset_route(self.request_time)
            self.forward_goal()

    def forward_goal(self):
        # Bound retained request data during a long run of rejected RViz clicks.
        # Without the older coordinates, any older ACK might be for the same
        # XY. Count those possibilities conservatively until they are drained.
        if len(self.awaiting_goal) >= 32:
            self.latest_pending = sum(x[0] == self.goal_id for x in self.awaiting_goal)
            self.older_pending = len(self.awaiting_goal) - self.latest_pending
            self.awaiting_goal.clear()
        if self.older_pending is None:
            self.awaiting_goal.append((self.goal_id, self.goal_xy, rospy.get_time()))
        else:
            self.latest_pending += 1
        self.goal_pub.publish(self.goal_msg)

    def accepted_cb(self, msg):
        with self.lock:
            stamp = msg.header.stamp.to_sec()
            xy = msg.pose.position.x, msg.pose.position.y
            if (msg.action != Marker.ADD or msg.header.frame_id.strip('/') != 'world' or
                    stamp <= self.marker_stamp or stamp > rospy.get_time()):
                return
            self.marker_stamp = stamp
            if self.older_pending is not None:
                if self.older_pending:
                    self.older_pending -= 1
                    if xy == self.goal_xy and self.request_time <= stamp and not self.accepted_time:
                        self.forward_goal()
                elif self.latest_pending and xy == self.goal_xy and self.request_time <= stamp:
                    self.accepted_time = stamp
                    self.latest_pending -= 1
                    if not self.latest_pending:
                        self.older_pending = None
                return
            # ROS delivers the planner's goal-marker stream in publication
            # order. Match the oldest possible request, including clicks that
            # have the same x/y but different yaws. A rejected click produces
            # no marker: resend the newest request once if its ACK could also
            # have belonged to an earlier click at the same coordinates.
            for index, (request, coordinates, sent_at) in enumerate(self.awaiting_goal):
                if coordinates != xy or stamp < sent_at:
                    continue
                for _ in range(index + 1):
                    self.awaiting_goal.popleft()
                if request == self.goal_id:
                    self.accepted_time = stamp
                elif xy == self.goal_xy and self.request_time <= stamp and not self.accepted_time:
                    self.forward_goal()
                break

    def trajectory_cb(self, msg):
        with self.lock:
            now = rospy.get_time()
            if msg.action in (msg.ACTION_ABORT, msg.ACTION_WARN_IMPOSSIBLE):
                self.reset_route(now)
            elif msg.action == msg.ACTION_ADD and msg.trajectory_id == 1 and msg.trajectory:
                # Native repairs wait for activation BEFORE publication. Only
                # segment 1 replaces the trajectory in mm_controller. Allow
                # the goal marker and the ADD to arrive in either TCP order.
                start = msg.header.stamp.to_sec()
                if self.boundary <= start <= now:
                    self.add_start = max(self.add_start, start)

    def progress_cb(self, msg):
        with self.lock:
            progress = (msg.header.stamp.to_sec(), msg.vector.x)
            if self.progress is None or progress[0] > self.progress[0]:
                self.progress = progress

    def base_cb(self, msg):
        with self.lock:
            v, w = msg.linear.x, msg.angular.z
            self.base = (rospy.get_time(), v, w) if math.isfinite(v) and math.isfinite(w) else None

    def reference_cb(self, msg):
        with self.lock:
            q = tuple(msg.desired.positions)
            if (tuple(msg.joint_names) != JOINTS or len(q) != 6 or
                    not all(math.isfinite(x) for x in q)):
                self.reference = None
                return
            stamp = msg.header.stamp.to_sec()
            if self.reference is None or stamp > self.reference[0]:
                self.reference = (stamp, q, msg.header.stamp)

    def feedback_cb(self, msg):
        with self.lock:
            q = tuple(msg.position)
            if tuple(msg.name) != JOINTS or len(q) != 6 or not all(math.isfinite(x) for x in q):
                self.feedback = None
                return
            stamp = msg.header.stamp.to_sec()
            if self.feedback is None or stamp > self.feedback[0]:
                self.feedback = (stamp, q, msg.header.stamp)

    def observation_cb(self, msg):
        with self.lock:
            stamp = msg.header.stamp.to_sec()
            if msg.header.frame_id.strip('/') == 'world' and fresh(stamp, rospy.get_time(), self.observation_age):
                self.observation_stamp = max(stamp, self.observation_stamp)

    def authority_cb(self, msg):
        with self.lock:
            self.stop_latched |= msg.stop_latched
            stamp = msg.header.stamp.to_sec()
            if self.authority is not None and stamp < self.authority[0] and not self.stop_latched:
                return
            until = msg.valid_until.to_sec()
            if self.authority is not None and stamp == self.authority[0]:
                until = min(until, self.authority[1])
            self.authority = (stamp, until, msg.feedback_valid and msg.enabled, msg.command_active)
            if self.stop_latched or not self.authority[2]:
                self.first_hold = 0.
                self.stop()

    def route_ready(self, now):
        if not self.accepted_time or self.progress is None or self.reference is None or self.base is None:
            return False
        progress_stamp, start = self.progress
        return (self.accepted_time <= self.add_start and abs(start - self.add_start) <= 1e-6 and
                self.boundary <= start <= now and
                fresh(progress_stamp, now, .15) and
                self.reference[0] >= start and fresh(self.reference[0], now, .15) and
                self.base[0] >= start and fresh(self.base[0], now, .10))

    def send_arm(self, q, target, stamp, now, dt):
        # Follow the native joint reference, synchronizing the six directions.
        # Clamp to both the URDF and the driver's measured 0.03 rad lead.
        delta = [clamp(pos, *bound) - current for current, pos, bound in zip(q, target, self.bounds)]
        scale = max([1.] + [abs(d) / min(.028, speed * dt) for d, speed in zip(delta, self.max_velocity)])
        velocities = []
        for d, prev, acc in zip(delta, self.last_arm_velocity, self.max_acceleration):
            speed = clamp(d / (dt * scale), prev - acc * dt, prev + acc * dt)
            velocities.append(clamp(speed, min(0., d / dt), max(0., d / dt)))
        cmd = JointState()
        cmd.header.stamp = stamp
        cmd.name = JOINTS
        cmd.position = [clamp(cur + clamp(speed * dt, -.028, .028), *bound)
                        for cur, speed, bound in zip(q, velocities, self.bounds)]
        # A measurement outside an allowed joint bound cannot be pulled back in
        # one jump. Stop issuing targets until a valid measurement is available.
        if any(abs(sent - measured) > .028 + 1e-9 for sent, measured in zip(cmd.position, q)):
            return False
        self.arm_pub.publish(cmd)
        self.last_arm_velocity = velocities
        self.last_arm_send = now
        self.last_arm_source = stamp
        return True

    def send_base(self, dt):
        _, v, w = self.base
        if v == 0. and w == 0.:
            self.stop()
            return
        limits = self.base_limits
        half_track = .5 * limits['track']
        scale = max(1., abs(v) / limits['vmax'], abs(w) / limits['wmax'],
                    (abs(v) + half_track * abs(w)) / limits['wheel_v'])
        pv, pw = self.last_base
        dv, dw = v / scale - pv, w / scale - pw
        step = max(1., abs(dv) / (dt * limits['accel']), abs(dw) / (dt * limits['angular_accel']),
                   (abs(dv) + half_track * abs(dw)) / (dt * limits['wheel_a']))
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = pv + dv / step, pw + dw / step
        if self.speed_limit is not None:
            cmd.linear.x = clamp(cmd.linear.x, -self.speed_limit, self.speed_limit)
        self.last_base = cmd.linear.x, cmd.angular.z
        self.base_pub.publish(cmd)

    def tick(self, event):
        with self.lock:
            if self.arm_pub is None:
                return
            now = rospy.get_time()
            reason = None
            if self.stop_latched:
                reason = 'piper_stop_latched'
            elif (self.authority is None or not self.authority[2] or
                  not fresh(self.authority[0], now, self.feedback_age) or now >= self.authority[1]):
                reason = 'waiting_for_driver'
            elif self.feedback is None or not fresh(self.feedback[0], now, self.feedback_age):
                reason = 'waiting_for_joint_feedback'
            elif not fresh(self.observation_stamp, now, self.observation_age):
                reason = 'waiting_for_obstacle_observation'
            if reason:
                self.status(reason)
                self.first_hold = 0.
                self.last_arm_velocity = [0.] * 6
                self.stop()
                return
            route = self.route_ready(now)
            emergency = self.speed_limit is not None and self.speed_limit <= .001
            route = route and not emergency
            active = self.first_hold > 0. and self.authority[0] >= self.first_hold and self.authority[3]
            if now - self.last_arm_send >= ARM_PERIOD:
                q = self.feedback[1]
                target = self.reference[1] if route and active else q
                stamp = min(self.feedback[2], self.reference[2]) if route and active else self.feedback[2]
                if stamp <= self.last_arm_source:
                    self.status('waiting_for_new_joint_source')
                    self.stop()
                    return
                if not self.send_arm(q, target, stamp, now, ARM_PERIOD):
                    self.status('joint_limit')
                    self.first_hold = 0.
                    self.stop()
                    return
                if not self.first_hold:
                    self.first_hold = now
            if active and route:
                self.status('following_native_reference')
                dt = .02 if event.last_real is None else clamp((event.current_real - event.last_real).to_sec(), .001, .05)
                self.send_base(dt)
            else:
                self.status('planner_stop' if emergency else
                            'waiting_for_native_reference' if active else 'waiting_for_arm_command_ack')
                self.stop()


if __name__ == '__main__':
    rospy.init_node('native_execution')
    execution = NativeExecution()
    rospy.spin()

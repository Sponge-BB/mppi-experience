"""Display each tracked obstacle's observed bounds and planar velocity on the real RViz route layer."""
import math
import threading

import rospy
from geometry_msgs.msg import Point
from sensor_msgs import point_cloud2
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray


BOUNDS = 'dynamic_obstacle_bounds'
DIRECTION = 'dynamic_obstacle_direction'
TIME_FIELDS = [PointField(name, i*4, PointField.FLOAT32, 1)
               for i, name in enumerate(('x', 'y', 'z', 'intensity'))]


def obstacle_geometry(cloud, horizon, sample_period, lifetime):
    """Draw the actual surface and common velocity consumed by the planner, keyed by track ID."""
    fields = ('x', 'y', 'z', 'vx', 'vy', 'track_id')
    in_wire_order = [f.name for f in sorted(cloud.fields, key=lambda f: f.offset) if f.name in fields]
    if set(in_wire_order) != set(fields):
        raise ValueError('dynamic observation has incomplete fields')
    indices = [in_wire_order.index(name) for name in fields]
    tracks = {}
    for row in point_cloud2.read_points(cloud, field_names=fields, skip_nans=True):
        x, y, z, vx, vy, track = (row[i] for i in indices)
        if not all(map(math.isfinite, (x, y, z, vx, vy))):
            continue
        if track not in tracks:
            tracks[track] = ([x, y, z], [x, y, z], vx, vy)
        low, high, _, _ = tracks[track]
        for i, coordinate in enumerate((x, y, z)):
            low[i] = min(low[i], coordinate)
            high[i] = max(high[i], coordinate)
    markers, samples = [], []
    for track, (low, high, vx, vy) in tracks.items():
        # The wire track ID is uint32, while visualization_msgs/Marker uses int32.
        marker_id = int(track) if track < 2**31 else int(track) - 2**32
        box = Marker(header=cloud.header, ns=BOUNDS, id=marker_id, type=Marker.LINE_LIST,
                     action=Marker.ADD, lifetime=lifetime)
        box.pose.orientation.w = 1.
        box.scale.x = .025
        box.color.r, box.color.g, box.color.b, box.color.a = 1., .43, .03, 1.
        corners = [Point(x, y, z) for x in (low[0], high[0])
                   for y in (low[1], high[1]) for z in (low[2], high[2])]
        for corner in range(8):
            for axis in (1, 2, 4):
                if not corner & axis:
                    box.points.extend((corners[corner], corners[corner | axis]))
        markers.append(box)
        start = Point(*((a+b)/2 for a, b in zip(low, high)))
        samples.append((start.x, start.y, start.z, 0.))
        speed = math.hypot(vx, vy)
        if speed <= 1e-6:
            continue
        for i in range(1, math.ceil(horizon/sample_period)+1):
            ahead = min(i*sample_period, horizon)
            samples.append((start.x+vx*ahead, start.y+vy*ahead, start.z, ahead))
        arrow = Marker(header=cloud.header, ns=DIRECTION, id=marker_id, type=Marker.ARROW,
                       action=Marker.ADD, lifetime=lifetime)
        arrow.pose.orientation.w = 1.
        arrow.points = [start, Point(start.x+vx*horizon, start.y+vy*horizon, start.z)]
        arrow.scale.x, arrow.scale.y = .035, .082
        arrow.scale.z = min(.12, .35*speed*horizon)
        arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 0., .52, .45, 1.
        markers.append(arrow)
    return markers, samples


class TrackedObstacleDisplay:
    def __init__(self, publisher, flow):
        self.publisher = publisher
        self.horizon = min(flow['planning_overlay_horizon'], flow['max_prediction_time'])
        self.sample_period = flow['planning_overlay_time_step']
        self.max_age = flow['max_age']
        self.future_tolerance = flow['future_stamp_tolerance']
        self.frame = 'world'
        self.visible = set()
        self.last_stamp = rospy.Time()
        self.lock = threading.Lock()
        # The old hai RViz already subscribes here. The planner still publishes
        # its full surface projection under the profile's separate surface topic.
        self.centres = rospy.Publisher('/remani_planner_node/grid_map/dynamic_prediction_nominal',
                                       PointCloud2, queue_size=1, latch=True)
        self.publish([], [], rospy.Time.now())
        self.subscriber = rospy.Subscriber(flow['topic'], PointCloud2, self.receive, queue_size=1)
        self.expiration = rospy.Timer(rospy.Duration(.05), self.expire)
        rospy.on_shutdown(self.clear)

    def publish(self, items, samples, stamp):
        current = {(m.ns, m.id) for m in items}
        header = Header(frame_id=self.frame, stamp=stamp)
        for ns, marker_id in sorted(self.visible-current):
            items.append(Marker(header=header, ns=ns, id=marker_id, action=Marker.DELETE))
        self.visible = current
        if items and self.publisher.get_num_connections():
            self.publisher.publish(MarkerArray(markers=items))
        self.centres.publish(point_cloud2.create_cloud(header, TIME_FIELDS, samples))

    def expire(self, _):
        with self.lock:
            now = rospy.Time.now()
            if self.visible and (now-self.last_stamp).to_sec() >= self.max_age:
                # PointCloud2 has no lifetime field; clear a still-open stationary RViz too.
                self.publish([], [], now)

    def clear(self):
        with self.lock:
            self.publish([], [], rospy.Time.now())

    def receive(self, cloud):
        with self.lock:
            if not self.publisher.get_num_connections() and not self.centres.get_num_connections():
                return
            stamp = cloud.header.stamp
            if stamp <= self.last_stamp:
                return
            age = (rospy.Time.now()-stamp).to_sec()
            # Ignore misdated packets. RViz also expires every marker directly if the source stops.
            if not -self.future_tolerance <= age < self.max_age:
                return
            self.last_stamp = stamp
            items, samples = [], []
            if cloud.header.frame_id.strip('/') == self.frame and cloud.width*cloud.height:
                try:
                    lifetime = rospy.Duration.from_sec(self.max_age-max(0., age))
                    items, samples = obstacle_geometry(cloud, self.horizon, self.sample_period, lifetime)
                except ValueError as exc:
                    rospy.logwarn_throttle(5., 'Cannot display tracked obstacle: %s', exc)
            self.publish(items, samples, stamp)

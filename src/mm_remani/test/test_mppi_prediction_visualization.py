"""Prediction observation must not alter control selection or failure."""
from pathlib import Path
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rospy
from sensor_msgs import point_cloud2
from sensor_msgs.msg import PointField
from std_msgs.msg import Header
from visualization_msgs.msg import Marker

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE/'scripts'))
sys.path.insert(0, str(PACKAGE/'scripts'/'mppi'))
from active_arm_mppi import WholeBodyMPPI
from active_arm_model import PiperArmModel
from rviz_prediction_robot import PredictionRobot
from dynamic_track_visualization import BOUNDS, DIRECTION, TrackedObstacleDisplay
from standby_whole_body_mppi import StandbyWholeBodyMPPI
from prediction_visualization import encode_prediction, decode_prediction
from mppi_prediction_visualizer import preview_pose, render_prediction, PredictionVisualizer
from whole_body_mppi import WholeBodyNode, reference_wait_hold


class Robot:
    def body_spheres_batch(self, q, base):
        spheres = np.zeros((len(q), 2, 4))
        spheres[:, :, :2] = base[:, None, :2]
        spheres[:, 0, 2] = .2
        spheres[:, 1, 2] = .6+q[:, 0]
        spheres[:, :, 3] = .05
        return spheres

    def configuration_gaps_batch(self, q):
        return np.ones(len(q))


class PredictionVisualizationTests(unittest.TestCase):
    def test_simulated_obstacles_do_not_change_the_vehicle_preview_rate(self):
        settings = {'~show_obstacle_boxes':True, '~delivered_only':True,
                    '/remani_planner_node/dynamic_point_flow':{'topic':'/dynamic_points'}}
        publishers = {}
        def publisher(topic, *_args, **_kwargs):
            publishers[topic] = Mock()
            return publishers[topic]
        with patch.object(rospy, 'get_param', side_effect=lambda key, default=None: settings.get(key, default)), \
                patch('mppi_prediction_visualizer.rospkg.RosPack') as packages, \
                patch.object(PiperArmModel, 'from_parameters'), patch('mppi_prediction_visualizer.PredictionRobot'), \
                patch('mppi_prediction_visualizer.TrackedObstacleDisplay') as boxes, \
                patch.object(rospy, 'Publisher', side_effect=publisher), patch.object(rospy, 'Timer') as timer:
            packages.return_value.get_path.return_value = '/tmp'
            view = PredictionVisualizer()
        boxes.assert_called_once_with(publishers['/remani_planner_node/global_traj_array'],
                                      settings['/remani_planner_node/dynamic_point_flow'])
        self.assertIsNone(view.route_overlay_pub)
        self.assertIsNotNone(view.preview_robot)
        self.assertAlmostEqual(timer.call_args.args[0].to_sec(), 1./15)

    def test_obstacle_bounds_direction_and_expiry_are_independent_of_vehicle_plan(self):
        publisher = Mock()
        publisher.get_num_connections.return_value = 1
        flow = dict(topic='/dynamic_points', planning_overlay_horizon=1.5,
                    planning_overlay_time_step=.1, max_prediction_time=1.5, max_age=.4, future_stamp_tolerance=.05)
        with patch.object(rospy, 'Subscriber'), patch.object(rospy, 'Publisher'), patch.object(rospy, 'Timer'), \
                patch.object(rospy, 'on_shutdown'), \
                patch.object(rospy.Time, 'now', return_value=rospy.Time.from_sec(99.7)):
            display = TrackedObstacleDisplay(publisher, flow)
        self.assertEqual(display.centres.publish.call_args.args[0].width, 0)
        fields = [PointField(name, 4*i, PointField.FLOAT32, 1) for i, name in
                  enumerate(('x', 'y', 'z', 'vx', 'vy'))]
        fields.append(PointField('track_id', 20, PointField.UINT32, 1))
        def observe(stamp, rows):
            header = Header(stamp=rospy.Time.from_sec(stamp), frame_id='world')
            display.receive(point_cloud2.create_cloud(header, fields, rows))
        with patch.object(rospy.Time, 'now', return_value=rospy.Time.from_sec(100.)):
            observe(99.8, [(0., 1., .2, .4, -.2, 13), (1., 2., .8, .4, -.2, 13),
                           (4., 2., .5, 0., 0., 17)])
            markers = publisher.publish.call_args.args[0].markers
            self.assertEqual([(m.ns, m.id) for m in markers], [(BOUNDS,13),(DIRECTION,13),(BOUNDS,17)])
            box, arrow, _ = markers
            self.assertEqual(len(box.points), 24)
            self.assertAlmostEqual(arrow.lifetime.to_sec(), .2)
            centres = list(point_cloud2.read_points(display.centres.publish.call_args.args[0]))
            self.assertEqual(len(centres), 17)  # 16 times for moving ID 13, one centre for stationary ID 17
            np.testing.assert_allclose(centres[15], [1.1,1.2,.5,1.5])
            start, end = arrow.points
            np.testing.assert_allclose([start.x,start.y,start.z], [.5,1.5,.5])
            np.testing.assert_allclose([end.x-start.x,end.y-start.y,end.z-start.z], [.6,-.3,0.])
            observe(99.85, [(0., 1., .2, 0., 0., 13)])
            markers = publisher.publish.call_args.args[0].markers
            self.assertEqual({(m.ns,m.id,m.action) for m in markers},
                             {(BOUNDS,13,Marker.ADD),(DIRECTION,13,Marker.DELETE),(BOUNDS,17,Marker.DELETE)})
            observe(99.9, [])
            clears = publisher.publish.call_args.args[0].markers
            self.assertEqual([(m.ns,m.id,m.action) for m in clears], [(BOUNDS,13,Marker.DELETE)])
            self.assertEqual(display.centres.publish.call_args.args[0].width, 0)
            observe(99.5, [(0., 1., .2, .4, 0., 13)])
            self.assertEqual(publisher.publish.call_count, 3)
            observe(99.95, [(0., 1., .2, .4, 0., 13)])
        with patch.object(rospy.Time, 'now', return_value=rospy.Time.from_sec(100.36)):
            display.expire(None)
            self.assertEqual(display.centres.publish.call_args.args[0].width, 0)
            self.assertTrue(all(m.action == Marker.DELETE for m in publisher.publish.call_args.args[0].markers))

    def kernel(self, standby=False):
        kind = StandbyWholeBodyMPPI if standby else WholeBodyMPPI
        return kind(Robot(), dict(vmax=.2, wmax=.35, accel=.25,
                    angular_accel=.8, track=.37, wheel_v=.2296, wheel_a=.2975),
                    (np.full(6, -1.), np.ones(6), np.full(6, .15), np.full(6, .35)),
                    [[0., .2, 0., 0., 0., 0.]], horizon=7, random_samples=4)

    def test_observation_preserves_selection_and_failure_in_both_modes(self):
        state = np.zeros(17)
        reference = np.c_[np.linspace(0., .8, 20), np.zeros((20, 2)), np.full(20, .12)]
        for standby in (False, True):
            for collision in (False, True):
                original = self.kernel(standby); observed = self.kernel(standby)
                observed.capture_rollouts = True
                snapshot = SimpleNamespace(query=lambda spheres, times:
                    (np.full(len(spheres), -1. if collision else 1.), np.zeros(len(spheres))))
                a, ai = original.plan(state, reference, np.zeros(6), snapshot, 100.)
                b, bi = observed.plan(state, reference, np.zeros(6), snapshot, 100.)
                self.assertEqual(ai['feasible'], bi['feasible'])
                self.assertIsNone(original.visual_rollouts)
                self.assertIsNotNone(observed.visual_rollouts)
                if a is None:
                    self.assertIsNone(b)
                    self.assertFalse(observed.visual_rollouts[1].any())
                else:
                    np.testing.assert_array_equal(a[0], b[0])
                    np.testing.assert_array_equal(a[1], b[1])
                wire = encode_prediction(100., .1, 0 if b is None else 1,
                                         observed.visual_rollouts, None if b is None else b[1])
                self.assertLess(wire.nbytes, 10*1024)
                self.assertEqual(decode_prediction(wire)['status'], 0 if b is None else 1)

    def test_invalid_packets_rejected_before_rendering(self):
        wire = encode_prediction(100., .1, 0, (np.zeros((2, 8, 3)), np.zeros(2)))
        for index, value in ((0, 0.), (2, np.nan), (4, 3.), (5, 1000.), (6, .5), (8, .5)):
            bad = wire.copy(); bad[index] = value
            with self.assertRaises(ValueError):
                decode_prediction(bad)
        with self.assertRaises(ValueError):
            decode_prediction(wire[:-1])

    def test_render_uses_source_time_physical_spheres_and_status(self):
        selected = np.zeros((8, 17)); selected[:, 0] = np.linspace(1., 1.14, 8)
        selected[:, 5] = np.linspace(0., .1, 8)
        # Two-arm-sphere test model needs four spheres for the compatibility
        # endpoint, so use a duplicated physical geometry with distinct z.
        model = Robot()
        physical = model.body_spheres_batch(selected[:, 5:11], selected[:, :3])
        model.body_spheres_batch = lambda q, base: np.tile(physical, (1, 2, 1))
        wire = encode_prediction(100., .1, 1, (selected[None, :, :3], [True]), selected)
        markers, path, _ = render_prediction(model, decode_prediction(wire))
        self.assertEqual(path.header.stamp.to_sec(), 100.)
        ghosts = [m for m in markers.markers if m.ns == 'mppi_whole_body_future']
        self.assertEqual(len(ghosts), 4)
        self.assertTrue(all(abs(m.scale.x-.1) < 1e-12 for m in ghosts))
        self.assertAlmostEqual(ghosts[0].points[0].x, 1.)
        self.assertAlmostEqual(ghosts[-1].points[0].x, 1.14)
        self.assertTrue(any('FIRST COMMAND DELIVERED' in m.text for m in markers.markers))

    def test_no_subscriber_disables_export_and_viewer_unsubscribes(self):
        node = WholeBodyNode.__new__(WholeBodyNode)
        node.visual_hz = 2.; node.last_visual = 0.
        node.rollout_pub = Mock(); node.rollout_pub.get_num_connections.return_value = 0
        self.assertFalse(node.visualization_due(100.))
        viewer = PredictionVisualizer.__new__(PredictionVisualizer)
        viewer.active_since = 0.
        viewer.marker_pub = Mock(); viewer.path_pub = Mock(); viewer.arm_pub = Mock()
        for publisher in (viewer.marker_pub, viewer.path_pub, viewer.arm_pub):
            publisher.get_num_connections.return_value = 0
        viewer.lock = threading.Lock(); viewer.latest = np.ones(20)
        subscriber = viewer.subscriber = Mock(); viewer.visible = False
        viewer.tick(None)
        subscriber.unregister.assert_called_once()
        self.assertIsNone(viewer.subscriber)
        self.assertIsNone(viewer.latest)

    def test_delivered_only_shows_selected_then_clears_undelivered_or_stale_prediction(self):
        selected = np.zeros((6, 17))
        selected[:, 0] = np.linspace(.2, .3, 6)
        selected[:, 2] = np.linspace(0., .7, 6)
        rollouts = (np.zeros((2, 6, 3)), [True, False])
        delivered = encode_prediction(100., .1, 1, rollouts, selected)
        viewer = PredictionVisualizer.__new__(PredictionVisualizer)
        viewer.active_since = 99.9
        viewer.delivered_only, viewer.visible = True, False
        viewer.preview_data = None
        viewer.preview_robot = Mock()
        viewer.preview_robot.markers.return_value = [Marker(ns='mppi_predicted_robot',
                                                            type=Marker.MESH_RESOURCE)]
        viewer.lock, viewer.subscriber = threading.Lock(), Mock()
        viewer.arm_pub, viewer.path_pub, viewer.marker_pub = Mock(), Mock(), Mock()
        for publisher in (viewer.arm_pub, viewer.path_pub, viewer.marker_pub):
            publisher.get_num_connections.return_value = 1
        spheres = np.zeros((6, 4, 4))
        spheres[:, 0, 2] = np.linspace(.9, .8, 6)
        spheres[:, :, 0] = selected[:, :1] + [0., .1, .2, .3]
        spheres[:, :, 3] = [.034, .05, .034, .05]
        viewer.model = Mock()
        viewer.model.body_spheres_batch.return_value = spheres
        packets_to_clear = (encode_prediction(100., .1, 0, rollouts, selected),
                            encode_prediction(100., .1, 2, rollouts, selected),
                            encode_prediction(100., .1, 1, rollouts),
                            encode_prediction(99., .1, 1, rollouts, selected),
                            encode_prediction(99.89, .1, 1, rollouts, selected),
                            delivered[:-1])
        with patch('mppi_prediction_visualizer.rospy.get_time', return_value=100.1), \
             patch('mppi_prediction_visualizer.rospy.Time.now', return_value=rospy.Time.from_sec(100.1)), \
             patch('mppi_prediction_visualizer.rospy.logwarn_throttle'):
            for packet in packets_to_clear:
                viewer.latest = delivered
                viewer.tick(None)
                arm = viewer.arm_pub.publish.call_args.args[0]
                self.assertEqual(arm.action, Marker.ADD)
                np.testing.assert_allclose([p.z for p in arm.points], spheres[:, 0, 2])
                path = viewer.path_pub.publish.call_args.args[0]
                np.testing.assert_allclose([p.pose.position.x for p in path.poses], selected[:, 0])
                markers = viewer.marker_pub.publish.call_args.args[0].markers
                self.assertTrue(all(m.action == Marker.ADD for m in markers))
                by_ns = {m.ns: m for m in markers if m.action == Marker.ADD}
                self.assertEqual(set(by_ns), {'mppi_arm', 'mppi_arm_endpoint',
                                 'mppi_selected_base', 'mppi_predicted_robot', 'mppi_base_heading'})
                self.assertEqual(by_ns['mppi_arm'], arm)
                self.assertEqual(arm.type, Marker.LINE_STRIP)
                endpoint = by_ns['mppi_arm_endpoint']
                self.assertEqual(endpoint.type, Marker.SPHERE)
                self.assertEqual(endpoint.pose.position, arm.points[-1])
                self.assertEqual(endpoint.header, arm.header)
                self.assertEqual(endpoint.lifetime, arm.lifetime)
                self.assertEqual(by_ns['mppi_selected_base'].points,
                                 [pose.pose.position for pose in path.poses])
                heading = by_ns['mppi_base_heading']
                self.assertEqual(heading.type, Marker.ARROW)
                self.assertEqual(heading.pose, path.poses[-1].pose)
                self.assertAlmostEqual(heading.pose.orientation.z, np.sin(.7/2))
                state, stamp = viewer.preview_robot.markers.call_args.args
                np.testing.assert_allclose(state, selected[0])
                self.assertEqual(stamp, arm.header.stamp)
                viewer.preview_robot.markers.reset_mock()
                viewer.model.body_spheres_batch.reset_mock()
                viewer.latest = packet
                viewer.tick(None)
                self.assertFalse(viewer.visible)
                self.assertEqual(viewer.arm_pub.publish.call_args.args[0].action, Marker.DELETE)
                self.assertEqual(viewer.path_pub.publish.call_args.args[0].poses, [])
                self.assertEqual(viewer.marker_pub.publish.call_args.args[0].markers[0].action,
                                 Marker.DELETEALL)
                viewer.model.body_spheres_batch.assert_not_called()
                viewer.preview_robot.markers.assert_not_called()

    def test_route_display_alone_receives_delivered_prediction_and_only_its_own_deletes(self):
        viewer = PredictionVisualizer.__new__(PredictionVisualizer)
        viewer.active_since, viewer.delivered_only, viewer.preview_robot = 0., True, None
        viewer.visible, viewer.preview_data = False, None
        viewer.lock, viewer.subscriber = threading.Lock(), Mock()
        viewer.marker_pub, viewer.path_pub, viewer.arm_pub = Mock(), Mock(), Mock()
        for pub in (viewer.marker_pub, viewer.path_pub, viewer.arm_pub):
            pub.get_num_connections.return_value = 0
        viewer.route_overlay_pub = Mock()
        viewer.route_overlay_pub.get_num_connections.return_value = 1
        viewer.model = Mock()
        viewer.model.body_spheres_batch.return_value = np.zeros((21, 67, 4))
        states = np.zeros((21, 17))
        states[:, 0] = np.linspace(0., .6, 21)
        with patch.object(rospy, 'get_time', return_value=100.1), \
                patch.object(rospy.Time, 'now', return_value=rospy.Time.from_sec(100.1)):
            viewer.latest = encode_prediction(100., .15, 1, None, states)
            viewer.tick(None)
            adds = viewer.route_overlay_pub.publish.call_args.args[0].markers
            self.assertEqual({m.ns for m in adds}, {'mppi_selected_base', 'mppi_base_heading',
                                                     'mppi_arm', 'mppi_arm_endpoint'})
            self.assertEqual(len(next(m for m in adds if m.ns == 'mppi_selected_base').points), 21)
            self.assertTrue(all(m.action == Marker.ADD for m in adds))
            viewer.latest = encode_prediction(100., .15, 0, None, states)
            viewer.tick(None)
            removed = viewer.route_overlay_pub.publish.call_args.args[0].markers
            self.assertEqual([(m.ns, m.id) for m in removed], [(m.ns, m.id) for m in adds])
            self.assertTrue(all(m.action == Marker.DELETE for m in removed))

    def test_preview_follows_each_sample_in_order_with_one_shared_base_and_arm_time(self):
        selected = np.zeros((3, 17))
        selected[:, 0] = [0., .1, .2]
        selected[:, 5] = [0., .2, 0.]
        selected[:, 10] = [0., -.4, .1]
        selected[:, 2] = np.deg2rad([179., -179., -178.])
        halfway = preview_pose(selected, .1, .05)
        np.testing.assert_allclose(halfway[[0, 5, 10]], [.05, .1, -.2])
        self.assertAlmostEqual(abs(halfway[2]), np.pi)
        for t, row in ((0., 0), (.1, 1), (.2, 2), (.6, 2)):
            state = preview_pose(selected, .1, t)
            np.testing.assert_allclose(state[[0, 5, 10]], selected[row, [0, 5, 10]])
            self.assertAlmostEqual(np.cos(state[2]), np.cos(selected[row, 2]))
        np.testing.assert_array_equal(preview_pose(selected[:1], .1, .7), selected[0])

    def test_real_display_selected_front_follows_the_delivered_yaw(self):
        states = np.zeros((3, 17))
        states[:, :2] = [1., 2.]
        states[:, 2] = [0., np.pi/4, np.pi/2]
        model = Mock()
        model.body_spheres_batch.return_value = np.zeros((3, 67, 4))
        packet = decode_prediction(encode_prediction(100., .15, 1, None, states))
        markers, base, _ = render_prediction(model, packet, selected_only=True, front_extent=.3)
        by_name = {m.ns:m for m in markers.markers}
        center = by_name['mppi_selected_base']
        front = by_name['mppi_selected_front']
        self.assertGreater(front.color.g, front.color.r)
        np.testing.assert_allclose([[p.x, p.y] for p in front.points],
                                   states[:,:2]+.3*np.c_[np.cos(states[:,2]), np.sin(states[:,2])])
        self.assertEqual(by_name['mppi_base_heading'].pose.position, front.points[-1])
        self.assertEqual(center.points, [pose.pose.position for pose in base.poses])
        self.assertTrue(all(p.x == 1. and p.y == 2. for p in center.points))

    def test_urdf_preview_preserves_height_and_exposes_wrist_roll(self):
        robot = PredictionRobot(PiperArmModel([[0., 0., 0., .1]]), .115)
        state = np.zeros(17)
        state[:3] = [1., -.4, .8]
        stamp = rospy.Time.from_sec(100.)
        first = robot.markers(state, stamp)
        state[10] = .45
        last = robot.markers(state, stamp)
        self.assertEqual([(m.id, m.mesh_resource) for m in first],
                         [(m.id, m.mesh_resource) for m in last])
        base = next(m for m in first if m.mesh_resource.endswith('/meshes/base_link.stl'))
        self.assertEqual(base.header.stamp, stamp)
        np.testing.assert_allclose([base.pose.position.x, base.pose.position.y, base.pose.position.z],
                                   [1., -.4, .115])
        self.assertEqual(base.pose, last[base.id].pose)
        wrist = next(m for m in first if m.mesh_resource.endswith('/camera_v3.dae'))
        self.assertNotEqual(wrist.pose.orientation, last[wrist.id].pose.orientation)

    def test_visualization_publication_failure_cannot_reject_control(self):
        node = WholeBodyNode.__new__(WholeBodyNode)
        node.rollout_pub = Mock(); node.rollout_pub.publish.side_effect = ValueError('display transport failed')
        node.reject = Mock()
        kernel = SimpleNamespace(dt=.1, visual_rollouts=(np.zeros((1, 8, 3)), [True]))
        with patch('whole_body_mppi.rospy.logwarn_throttle'):
            node.publish_prediction(kernel, np.zeros((8, 17)), 100., 1)
        node.reject.assert_not_called()

    def test_hold_braking_prediction_uses_its_actual_half_step(self):
        kernel = self.kernel(); state = np.zeros(17); state[3] = .1
        _, prediction = reference_wait_hold(kernel, state)
        node = WholeBodyNode.__new__(WholeBodyNode); node.rollout_pub = Mock()
        node.publish_prediction(kernel, prediction, 100., 1, kernel.dt/2)
        packet = decode_prediction(node.rollout_pub.publish.call_args.args[0].data)
        self.assertEqual(packet['dt'], .05)
        self.assertEqual(len(packet['selected']), len(prediction))

    def test_selected_route_each_cycle_and_clear_before_solver(self):
        node = WholeBodyNode.__new__(WholeBodyNode)
        node.rate = 20./3.
        node.visual_hz, node.last_visual = 2., 100.
        node.selected_prediction_each_cycle = True
        node.rollout_pub = Mock()
        node.rollout_pub.get_num_connections.return_value = 0
        self.assertFalse(node.visualization_due(100.01))
        node.rollout_pub.get_num_connections.return_value = 1
        self.assertTrue(node.visualization_due(100.01))
        kernel = SimpleNamespace(dt=.15, visual_rollouts=(np.zeros((6, 21, 3)), [True]*6))
        selected = np.arange(21*17, dtype=float).reshape(21, 17)
        node.publish_prediction(kernel, selected, 100., 1)
        packet = decode_prediction(node.rollout_pub.publish.call_args.args[0].data)
        np.testing.assert_array_equal(packet['selected'], selected)
        self.assertFalse(len(packet['candidates']))
        node.publish_prediction(None, None, 100.15, 0)
        cleared = decode_prediction(node.rollout_pub.publish.call_args.args[0].data)
        self.assertEqual(cleared['status'], 0)
        self.assertFalse(len(cleared['selected']) or len(cleared['candidates']))

    def test_search_stream_survives_rejected_selection_and_expires(self):
        node = WholeBodyNode.__new__(WholeBodyNode)
        node.search_pub, node.rate = Mock(), 20./3.
        kernel = WholeBodyMPPI.__new__(WholeBodyMPPI)
        kernel.capture_rollouts, kernel.collect_search_batches, kernel.visual_rollouts = True, True, None
        kernel.dt = .15
        short = np.zeros((1, 2, 17))
        short[0, -1, 0] = .02
        kernel.record_visual_rollouts(short, [False], reset=True)
        kernel.record_visual_rollouts(np.ones((1, 5, 17)), [True], reset=True)
        node.publish_search(kernel, 100.)
        viewer = PredictionVisualizer.__new__(PredictionVisualizer)
        viewer.search_pub, viewer.active_since, viewer.search_front_extent = Mock(), 0., .30
        packet = node.search_pub.publish.call_args.args[0]
        with patch.object(rospy, 'get_time', return_value=100.1):
            viewer.receive_search(packet)
        marks = viewer.search_pub.publish.call_args.args[0].markers
        feasible, feasible_end, rejected, rejected_end = marks
        self.assertEqual([m.ns for m in marks], ['mppi_candidates_feasible']*2 + ['mppi_candidates_infeasible']*2)
        self.assertEqual([m.type for m in marks], [Marker.LINE_LIST, Marker.SPHERE_LIST]*2)
        self.assertEqual([len(m.points) for m in marks], [16,1,16,1])
        self.assertAlmostEqual(rejected.points[7].x, .02)
        self.assertAlmostEqual(rejected.points[-1].x, .32)
        self.assertEqual(rejected_end.points, [rejected.points[-1]])
        self.assertEqual(feasible_end.points, [feasible.points[-1]])
        self.assertTrue(all(abs(m.lifetime.to_sec() - .65) < 1e-6 for m in marks))
        with patch.object(rospy, 'get_time', return_value=101.):
            viewer.receive_search(packet)
        self.assertEqual(viewer.search_pub.publish.call_count, 1)
        node.publish_search(None, 101.)
        with patch.object(rospy, 'get_time', return_value=101.):
            viewer.receive_search(node.search_pub.publish.call_args.args[0])
        clears = viewer.search_pub.publish.call_args.args[0].markers
        self.assertEqual([(m.ns, m.id) for m in clears], [(m.ns, m.id) for m in marks])
        self.assertTrue(all(m.action==Marker.DELETE for m in clears))


if __name__ == '__main__':
    unittest.main()

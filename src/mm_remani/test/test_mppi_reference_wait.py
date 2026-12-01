"""Reference waits renew only freshly validated holds; no ROS master or CAN."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import test_mppi_execution_gate as gates
from whole_body_mppi import WholeBodyNode, REFERENCE_WAIT_HOLD_REASONS, reference_wait_hold


class ReferenceWaitDeliveryTests(unittest.TestCase):
    solve = gates.ExecutionDeliveryTests.solve
    feed = gates.ExecutionDeliveryTests.feed
    cycle = gates.ExecutionDeliveryTests.cycle

    def setUp(self):
        gates.ExecutionDeliveryTests.setUp(self)
        node = self.node
        node.kernel.H = 8
        node.kernel.lease_brake_states = Mock(side_effect=lambda state, controls, lease:
                                              np.tile(state, (4, 1)))
        node.reference.active = True
        node.reference.goal_stamp = 95.
        node.reference.navigation = node.kernel
        node.reference.status = Mock(return_value={'reference_status': 'waiting_native_progress'})
        self.wait_reason = 'waiting_native_progress'
        node.reference.plan = Mock(side_effect=self.waiting_solver)

    def waiting_solver(self, *_):
        self.during_solve()
        return None, {'reference_status': self.wait_reason, 'reference_revision': 0}

    def test_seven_hundred_ms_wait_keeps_real_command_cadence_without_extending_timeout(self):
        # Model the unchanged .30 s source-stamped watchdog, rather than merely
        # asserting a hold helper exists. A .70 s future activation used to
        # leave every arm command absent throughout this interval.
        driver_deadline = 100.3
        for i in range(9):
            now = 100.+.1*i
            self.assertLess(now, driver_deadline)
            self.feed(gates.message(now), now=now)
            self.node.base_stamp = self.node.joint_stamp = now
            self.cycle()
            arm = self.node.arm_pub.publish.call_args.args[0]
            self.assertAlmostEqual(arm.header.stamp.to_sec(), now)
            driver_deadline = arm.header.stamp.to_sec()+.30
        self.assertEqual(self.node.arm_pub.publish.call_count, 9)
        for call in self.node.base_pub.publish.call_args_list:
            self.assertEqual((call.args[0].linear.x, call.args[0].angular.z), (0., 0.))
        self.node.fault_pub.publish.assert_not_called()
        self.assertIsNone(self.node.sent_navigation_goal)

    def test_hold_uses_latest_feedback_and_collision_check_instead_of_old_arm_target(self):
        self.feed(gates.message(100.))
        self.during_solve = lambda: setattr(self.node, 'joints', np.r_[np.full(6, .12), np.zeros(6)])
        self.checked[5:11] = .121
        with patch('whole_body_mppi.rospy.get_time', return_value=100.), \
                patch('whole_body_mppi.checked_first_step', return_value=self.checked) as checked:
            self.node.cycle()
        np.testing.assert_allclose(checked.call_args.args[1][5:11], .12)
        np.testing.assert_array_equal(checked.call_args.args[2], np.zeros(8))
        self.assertIs(checked.call_args.args[3], self.node.snapshot)
        np.testing.assert_allclose(self.node.arm_pub.publish.call_args.args[0].position, .121)

    def test_invalid_latest_map_does_not_get_a_hold_heartbeat(self):
        self.feed(gates.message(100.))
        with patch('whole_body_mppi.rospy.get_time', return_value=100.), \
                patch('whole_body_mppi.checked_first_step', side_effect=ValueError('unsafe_hold')):
            self.node.cycle()
        self.node.arm_pub.publish.assert_not_called()

    def test_stale_feedback_or_cloud_does_not_get_a_hold_heartbeat(self):
        for invalid in ('state', 'cloud'):
            with self.subTest(invalid=invalid):
                self.setUp(); self.feed(gates.message(100.))
                if invalid == 'state':
                    self.node.joint_stamp = 99.
                else:
                    self.node.snapshot.fresh = lambda now: False
                self.cycle()
                self.node.reference.plan.assert_not_called()
                self.node.arm_pub.publish.assert_not_called()

    def test_stop_arriving_during_wait_plan_still_latches_and_blocks_delivery(self):
        self.feed(gates.message(100.))
        self.during_solve = lambda: self.feed(gates.message(100.01, stopped=True), now=100.01)
        self.cycle()
        self.assertTrue(self.node.execution_latched)
        self.node.arm_pub.publish.assert_not_called()

    def test_cancel_invalid_progress_and_collision_failures_never_fall_back_to_hold(self):
        for reason in ('native_reference_cancelled', 'native_progress_stale',
                       'invalid_native_progress', 'no_feasible_candidate'):
            with self.subTest(reason=reason):
                self.setUp(); self.feed(gates.message(100.))
                self.wait_reason = reason
                self.cycle()
                self.node.arm_pub.publish.assert_not_called()
                self.node.kernel.lease_brake_states.assert_not_called()

    def test_progress_becoming_ready_during_checked_hold_does_not_clear_recovery(self):
        self.feed(gates.message(100.))
        self.node.reference.status.return_value = {'reference_status': 'native_reference_ready'}
        self.cycle()
        self.node.arm_pub.publish.assert_called_once()
        self.node.fault_pub.publish.assert_not_called()

    def test_detour_handoff_holds_with_checked_feedback_and_fresh_obstruction(self):
        self.feed(gates.message(100.))
        self.wait_reason = 'waiting_detour_handoff'
        self.node.reference.obstruction_at = Mock(return_value=(1., .2))
        self.node.reference.status.return_value = {'reference_status': 'native_reference_ready'}
        with patch('whole_body_mppi.rospy.get_time', return_value=100.), \
                patch('whole_body_mppi.checked_first_step', return_value=self.checked) as check:
            self.node.cycle()
        np.testing.assert_array_equal(check.call_args.args[2], np.zeros(8))
        self.assertEqual(check.call_args.args[-1], (1., .2))
        self.node.arm_pub.publish.assert_called_once()
        cmd = self.node.base_pub.publish.call_args.args[0]
        self.assertEqual((cmd.linear.x, cmd.angular.z), (0., 0.))
        self.node.fault_pub.publish.assert_not_called()

    def test_handoff_gap_opening_during_nominal_solve_cannot_deliver_old_yaw(self):
        self.feed(gates.message(100.))
        node = self.node
        node.sent_command, node.sent_navigation_goal = True, node.reference.goal_stamp
        node.reference.plan.side_effect = self.solve
        node.reference.status.return_value = {'reference_status': 'waiting_detour_handoff'}
        self.cycle()
        node.arm_pub.publish.assert_not_called()
        self.assertEqual(node._last_rejection_reason, 'waiting_detour_handoff_before_delivery')
        self.assertEqual(node.base_pub.publish.call_args.args[0].angular.z, 0.)
        node.fault_pub.publish.assert_not_called()

    def test_only_published_turn_marks_the_detour_on_this_identity(self):
        for limit in (0., .05):
            with self.subTest(limit=limit):
                self.setUp()
                self.feed(gates.message(100.))
                node = self.node
                node.safety_speed_limit = limit
                node.reference.detour_reference_start = None
                node.reference.native = SimpleNamespace(start=98.)
                node.reference.obstruction_at = Mock(return_value=(1., .2))
                node.snapshot.header = np.full(32, .05)
                node.reference.status.return_value = {'reference_status': 'native_reference_ready',
                                                      'native_gear_block': 0}
                node.reference.plan.side_effect = None
                controls = np.array([[.02, -.1, 0., 0., 0., 0., 0., 0.]])
                node.reference.plan.return_value = ((controls, self.predicted), dict(
                    selection='obstruction_arc', selected_family='right',
                    source_stamp=98., native_gear_block=0,
                    base_obstruction_search={'hit_xy': (1., .2)}))
                self.cycle()
                node.arm_pub.publish.assert_called_once()
                self.assertEqual(node.reference.detour_reference_start, 98. if limit else None)

    def test_only_explicit_reference_waits_are_eligible_and_helper_outputs_zero_intent(self):
        self.assertNotIn('native_progress_stale', REFERENCE_WAIT_HOLD_REASONS)
        controls, _ = reference_wait_hold(self.node.kernel, np.zeros(17))
        np.testing.assert_array_equal(controls, np.zeros((8, 8)))

    def test_local_arc_is_reassociated_at_publication_while_waiting(self):
        hit = (1., .20)
        for latest, published in (((7, hit), True), ((8, hit), False),
                ((7, (1., .32)), False), (None, False)):
            with self.subTest(latest=latest):
                self.setUp()
                self.feed(gates.message(100.))
                node = self.node
                node.snapshot.header = np.full(32, .05)
                node.reference.obstruction_at = Mock(return_value=None)
                node.reference.route_track_at = Mock(side_effect=[(7, hit), latest])
                node.reference.status.side_effect = lambda now, yaw, *, current_local_detour: dict(
                    reference_status=('native_reference_ready' if current_local_detour else 'waiting_detour_handoff'),
                    native_gear_block=0)
                node.reference.plan.side_effect = None
                controls = np.array([[.02, -.1, 0., 0., 0., 0., 0., 0.]])
                node.reference.plan.return_value = ((controls, self.predicted), dict(
                    selection='obstruction_arc', selected_family='right', source_stamp=98., native_gear_block=0,
                    base_obstruction_search=dict(hit_xy=hit, local_track_id=7)))
                node.reference.native = SimpleNamespace(start=98.)
                self.cycle()
                self.assertEqual(node.reference.route_track_at.call_count, 2)
                self.assertEqual(node.arm_pub.publish.called, published)
                if not published:
                    self.assertEqual(node._last_rejection_reason, 'reference_changed_before_delivery')


class PendingLocalDetourTests(unittest.TestCase):
    def setUp(self):
        from test_mppi_future_handoff import ObservedDetourTests
        import test_mppi_native_phase as phases
        self.fixture = ObservedDetourTests()
        self.fixture.setUp()
        self.ad = self.fixture.ad
        self.ad.detour_reference_start = 10.1
        self.ad.feed_trajectory(phases.trajectory(start=20.7), 20.2)
        self.fixture.frame(20.50)
        self.ad.feed_progress(phases.progress(20.50, phase=0., scale=0., start=20.7), 20.50)
        self.phases = phases
        self.selection, self.track = 'obstruction_arc', 11
        self.during_plan = lambda: None
        self.tracking = None
        self.fixture.k.plan = self.solve

    def solve(self, state, reference, arm, snapshot, now, *, tracking):
        self.tracking = tracking
        self.during_plan()
        return (np.zeros((8, 8)), np.zeros((9, 17))), dict(
            selection=self.selection, base_obstruction_search=dict(local_track_id=self.track))

    def plan(self):
        return self.ad.plan(self.fixture.state, None, None, self.fixture.snap, self.fixture.now)

    def test_waiting_splice_only_accepts_current_local_checked_arc(self):
        for selection, track, accepted in (('obstruction_arc', 11, True), ('nominal', 11, False),
                                          ('obstruction_arc', 12, False), ('obstruction_yield', 11, False)):
            with self.subTest(selection=selection, track=track):
                self.selection, self.track = selection, track
                result, info = self.plan()
                self.assertEqual(result is not None, accepted)
                self.assertEqual(info['source_stamp'], 10.1)
                self.assertEqual(info['reference_status'], 'native_reference_ready' if accepted else 'waiting_detour_handoff')
                self.assertEqual(self.tracking['local_route_track'], (11, (1.23, .10)))
                self.assertNotIn('observed_detour_side', self.tracking)
        self.assertEqual(self.ad.status(20.50)['reference_status'], 'waiting_detour_handoff')

    def test_pending_route_does_not_hide_new_obstruction_or_revive_lost_observation(self):
        self.ad.detour_reference_start = None
        self.assertIsNotNone(self.plan()[0])
        self.assertEqual(self.tracking['local_route_track'], (11, (1.23, .10)))
        self.ad.detour_reference_start = 10.1
        for fields in (dict(ids=()), dict(xy=(1.25, .9)), dict(map_stamp=18.)):
            with self.subTest(fields=fields):
                self.fixture.frame(20.50, **fields)
                self.tracking = None
                result, info = self.plan()
                self.assertIsNone(result)
                self.assertIsNone(self.tracking)
                self.assertEqual(info['reference_status'], 'waiting_detour_handoff')

    def test_activation_or_cancel_during_solve_invalidates_checked_local_arc(self):
        for event in ('activate', 'cancel'):
            with self.subTest(event=event):
                self.setUp()
                if event == 'activate':
                    self.during_plan = lambda: setattr(self.fixture, 'now', 20.70)
                else:
                    msg = self.phases.trajectory()
                    msg.action = 2
                    self.during_plan = lambda: self.ad.feed_trajectory(msg, 20.51)
                result, info = self.plan()
                self.assertIsNone(result)
                self.assertEqual(info['reference_status'], 'reference_changed_during_plan')
                self.assertIsNone(self.ad.route_track_at(self.fixture.now, self.fixture.snap, self.fixture.state))


class StationaryRejoinSamplingTests(unittest.TestCase):
    def test_only_a_fresh_stationary_final_gear_return_can_match_resampled_points(self):
        from scipy.spatial import cKDTree
        from test_mppi_frozen_guidance import DeliveredCorridorTests
        import test_mppi_native_phase as phases

        for case in ('valid', 'moving', 'translated', 'other_goal', 'different_track',
                     'unissued', 'not_frozen', 'new_standing_interval', 'expired', 'cancelled'):
            with self.subTest(case=case):
                f = DeliveredCorridorTests()
                f.start_pass()
                points = np.array([[x, y, z] for x in (1.10, 1.20, 1.30)
                                   for y in (.00, .12) for z in (.0, .12, .24, .36)])
                tree = cKDTree(points)
                f.scene.groups = [(np.zeros(3), tree)]
                f.adapter.goal_pose[:2] = f.adapter.native.refs[-1][-1, :2]
                f.enable_measured_rejoin()
                if case == 'unissued':
                    f.adapter.delivered_pass.pop('rejoin')
                f.interrupted()
                f.now += .01
                frozen = .1 if case == 'not_frozen' else 0.
                f.adapter.feed_progress(phases.progress(f.now, phase=.205, scale=frozen), f.now)
                f.scene.header[[3,18]] = f.now
                # The two shifted height samplings fill the same finite body's
                # footprint. Few new returns coincide within half a cell.
                extra = np.vstack((points+[0., 0., .034], points-[0., 0., .034]))
                extra = extra[(extra[:, 2] > 0.) & (extra[:, 2] < .36)]
                dense = np.vstack((points, extra))
                if case == 'translated':
                    dense[:, 0] += .02
                newer = cKDTree(dense)
                f.scene.groups = [(np.array([.10 if case=='moving' else 0., 0., 0.]), newer)]
                self.assertFalse(f.scene._same_observed_surface(tree, newer, .05))
                self.assertFalse(f.scene._same_visible_face(tree, newer, .05))
                if case == 'other_goal':
                    f.adapter.goal_pose[0] += .20
                if case == 'different_track':
                    f.scene.track_ids = (8,)
                if case == 'new_standing_interval':
                    f.scene.stationary_since[7] = (f.now, (newer.mins[:2], newer.maxes[:2]))
                if case == 'expired':
                    f.now += .46
                    f.adapter.feed_progress(phases.progress(f.now, phase=.205, scale=0.), f.now)
                    f.scene.header[[3,18]] = f.now
                if case == 'cancelled':
                    cancel = phases.trajectory()
                    cancel.action = 2
                    f.adapter.feed_trajectory(cancel, f.now)
                guidance = f.guidance()
                if case == 'valid':
                    self.assertEqual(guidance['stage'], 'rejoin')
                    self.assertEqual(f.adapter.delivered_pass['identity'][0], f.adapter.revision)
                else:
                    self.assertIsNone(guidance)


if __name__ == '__main__':
    unittest.main()

"""Bounded wait after an externally blocked navigation solve, without ROS I/O."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_mppi_execution_gate as driver
from whole_body_mppi import ArmHoldEpisode, AvoidanceEpisode, Snapshot


class ObstacleStopRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.fixture = driver.ExecutionDeliveryTests(methodName='runTest')
        self.fixture.setUp()
        self.node = node = self.fixture.node
        node.bounded_obstacle_stop_retry_s = .60
        node.hold_obstacle_endpoint_in_preview = True
        node.kernel.H = 3
        node.kernel.collision_dt = .05
        node.kernel.lease_brake_states = Mock(return_value=self.fixture.predicted)
        node.reference.active = True
        node.reference.goal_stamp = 99.
        node.reference.native = NS(start=99.5)
        node.reference.navigation = node.kernel
        node.reference.obstruction_at = Mock(return_value=np.array([.7, .1]))
        node.reference.status = Mock(return_value=dict(
            reference_status='native_reference_ready', native_gear_block=0))
        node.reference.plan = Mock(side_effect=self.solve)
        node.sent_command = True
        node.sent_navigation_goal = 99.
        node.base[3] = .035
        node.joints[:6] = .08
        node.joints[6] = .16
        self.feasible = False
        self.selection = None
        self.geometry_error = None
        self.brake_bounds = True
        self.checked_controls = []
        self.callback = lambda: None

    def solve(self, *_):
        control = None
        if self.feasible:
            control = (np.array([[.02, 0., .05, 0., 0., 0., 0., 0.]]), self.fixture.predicted)
        return control, dict(feasible=int(self.feasible), selection=self.selection,
            selected_family='yield' if self.selection == 'obstruction_yield' else None,
            source_stamp=self.node.reference.native.start, reference_status='native_reference_ready',
            native_gear_block=0, structured_external_gaps=[-.3],
            structured_bounds_valid=[self.brake_bounds], structured_configuration_gaps=[.003],
            structured_braking_stopped=[True])

    def check(self, kernel, state, control, snapshot, now, *hit, **options):
        self.checked_controls.append(control.copy())
        if np.all(control == 0):
            # A zero base request goes out immediately. A measured-position
            # hold is permitted only after checking from the actual velocities.
            self.assertEqual(self.node.base_pub.publish.call_args.args[0].linear.x, 0.)
            self.assertEqual(state[3], .035)
            self.assertEqual(state[11], .16)
            np.testing.assert_array_equal(hit[0], [.7, .1])
            self.assertIn('forecast_timing', options)
        self.callback()
        if self.geometry_error:
            raise ValueError(self.geometry_error)
        return state.copy()

    def tick(self, elapsed, observed=None, refresh_driver=True, groups=True, valid=True,
             wall_clock=None, track_ids=()):
        now = 100. + elapsed
        header = np.zeros(32)
        header[[3, 4, 15, 16, 18, 19, 28]] = [
            now, int(valid), .30, 1.5, now if observed is None else observed, 1., 1.]
        header[11] = .05
        self.node.snapshot = Snapshot(header, np.ones((2, 2, 2)), [object()] if groups else [],
                                      track_ids=track_ids)
        self.node.base_stamp = self.node.joint_stamp = now
        self.fixture.now = now
        if refresh_driver:
            self.fixture.feed(driver.message(now), now=now)
        with patch('whole_body_mppi.rospy.get_time', return_value=now), \
                patch('whole_body_mppi.time.monotonic', side_effect=wall_clock, return_value=elapsed), \
                patch('whole_body_mppi.checked_first_step', side_effect=self.check):
            self.node.cycle()
        return json.loads(self.node.info_pub.publish.call_args.args[0].data)['state']

    def fault(self):
        return [call.args[0].data for call in self.node.fault_pub.publish.call_args_list]

    def start_pass(self):
        node = self.node
        node.continue_observed_detour = True
        node.reference.pending = None
        node.reference.detour_hit = Mock(return_value=np.array([.7, .1]))
        node.reference.delivered_pass = dict(identity=(node.reference.revision, 0, 7, 'right'),
                                             entry=node.base[:2]-np.array([.25, .05]))
        def alongside(*args):
            result, info = self.solve(*args)
            info['base_obstruction_search'] = dict(track_id=7, hit_xy=[.7,.1])
            return result, info
        node.reference.plan.side_effect = alongside

    def start_blocked_handoff(self):
        self.start_pass()
        node = self.node
        node.reference.delivered_pass = None
        node.refresh_pub = Mock()
        node.refresh_pub.get_num_connections.return_value = 1
        node.refresh_episode = AvoidanceEpisode()
        node.arm_hold_episode = ArmHoldEpisode(.06)
        node.refresh_episode.observe(node.reference.goal_stamp, True, True, 99.9)

    def test_checked_handoff_requests_one_new_episode_and_resumes_on_new_scan(self):
        self.start_blocked_handoff()
        for elapsed in (0., .15, .31, .48, .67):
            self.assertEqual(self.tick(elapsed, track_ids=(7,)), 'braking_for_new_obstacle_scan')
            self.assertEqual(self.fault(), [])
        packets = [call.args[0].data for call in self.node.refresh_pub.publish.call_args_list]
        self.assertEqual(len(packets), 5)
        self.assertEqual({packet[9] for packet in packets}, {100.})
        self.assertEqual({tuple(packet[2:4]) for packet in packets}, {(99., 99.5)})
        self.assertEqual(self.node.obstacle_stop_retry.handoff_track, 7)
        self.feasible = True
        self.assertEqual(self.tick(.80, observed=100.67, track_ids=(7,)), 'braking_for_new_obstacle_scan')
        self.assertEqual(self.tick(.93, track_ids=(7,)), 'command_delivered')
        self.assertEqual(self.node.base_pub.publish.call_args.args[0].linear.x, .02)
        self.assertIsNone(self.node.obstacle_stop_retry)

    def test_checked_handoff_ends_at_fixed_cap_and_never_restarts_in_place(self):
        self.start_blocked_handoff()
        for i in range(14):
            self.assertEqual(self.tick(.15*i, track_ids=(7,)), 'braking_for_new_obstacle_scan')
        self.assertAlmostEqual(self.node.obstacle_stop_retry.deadline, 2.1)
        arms = self.node.arm_pub.publish.call_count
        self.assertEqual(self.tick(2.11, track_ids=(7,)), 'obstacle_stop_retry_exhausted')
        self.feasible = True
        self.assertEqual(self.tick(2.26, track_ids=(7,)), 'obstacle_stop_retry_exhausted')
        self.assertEqual(self.node.arm_pub.publish.call_count, arms)
        self.assertEqual(self.fault(), [True, True])

    def test_feasible_zero_on_old_reference_cannot_rearm_a_blocked_handoff(self):
        self.start_blocked_handoff()
        for elapsed in (0., .20, .40):
            self.assertEqual(self.tick(elapsed, track_ids=(7,)), 'braking_for_new_obstacle_scan')
        deadline = self.node.obstacle_stop_retry.deadline
        self.feasible = True
        positive = self.node.reference.plan.side_effect

        def nominal_hold(*args):
            (controls, states), info = positive(*args)
            controls[0, :2] = 0.
            return (controls, states), dict(info, mode='nominal')

        self.node.reference.plan.side_effect = nominal_hold
        self.assertEqual(self.tick(.61,track_ids=(7,)), 'command_delivered')
        self.assertEqual(self.node.obstacle_stop_retry.deadline, deadline)
        self.assertEqual(self.fault(), [])
        self.assertEqual(self.tick(deadline+.01,track_ids=(7,)), 'obstacle_stop_retry_exhausted')

    def test_unidentified_track_or_failed_refresh_or_unsafe_stop_cannot_buy_time(self):
        for case in ('old_scan', 'changed_blocker', 'no_receiver', 'failed_publish', 'unsafe_brake'):
            with self.subTest(case=case):
                self.setUp()
                self.start_blocked_handoff()
                self.assertEqual(self.tick(0., track_ids=(7,)), 'braking_for_new_obstacle_scan')
                if case == 'failed_publish':
                    self.node.refresh_pub.publish.side_effect = RuntimeError('disconnected')
                if case == 'no_receiver':
                    self.node.refresh_pub.get_num_connections.return_value = 0
                if case == 'unsafe_brake':
                    self.geometry_error = 'command_hold_or_braking_rejected_by_latest_state_or_map'
                with patch('whole_body_mppi.rospy.logwarn_throttle'):
                    kind = self.tick(.20, observed=100. if case=='old_scan' else None,
                                     track_ids=(8 if case=='changed_blocker' else 7,))
                self.assertEqual(kind, self.geometry_error or 'braking_for_new_obstacle_scan')
                self.assertLessEqual(self.node.obstacle_stop_retry.deadline, .60)
                self.assertEqual(self.tick(.61, track_ids=(7,)), 'obstacle_stop_retry_exhausted')

    def test_verified_stops_along_an_executed_pass_can_bridge_one_forecast(self):
        self.start_pass()
        for elapsed in (0., .15, .30, .45, .61, .85, 1.10, 1.32, 1.48):
            self.assertEqual(self.tick(elapsed, track_ids=(7,)), 'braking_for_new_obstacle_scan')
            self.assertEqual(self.fault(), [])
            self.assertLessEqual(self.node.obstacle_stop_retry.deadline, 1.5)
        self.assertEqual(self.tick(1.51, track_ids=(7,)), 'obstacle_stop_retry_exhausted')
        self.assertEqual(self.fault(), [True])

    def test_native_solver_without_an_arc_keeps_an_actual_pass_through_a_brief_speed_change(self):
        self.start_pass()
        self.node.reference.plan.side_effect = self.solve  # no candidate-specific track in diagnostics
        for elapsed in (0., .15, .30, .45, .61):
            self.assertEqual(self.tick(elapsed, track_ids=(7,)), 'braking_for_new_obstacle_scan')
            self.assertEqual(self.fault(), [])
        self.feasible = True
        self.assertEqual(self.tick(.78, track_ids=(7,)), 'command_delivered')
        self.assertIsNone(self.node.obstacle_stop_retry)
        self.assertEqual(self.fault(), [False])

    def test_only_the_actual_goal_and_contained_final_curve_can_retain_a_plain_navigation_stop(self):
        for case in ('inside', 'passing_near_goal', 'wrong_pose', 'earlier_gear', 'arm_not_ready', 'moving'):
            with self.subTest(case=case):
                self.setUp()
                self.start_pass()
                n = self.node
                n.reference.delivered_pass = None
                n.reference.plan.side_effect = self.solve
                n.reference.goal_pose = np.r_[n.base[:2]+.04,0.]
                n.reference.yaw_hold_speed = .04
                xy = n.reference.goal_pose[:2]
                poses = np.array([[xy[0]-.06, xy[1], .2, .02],
                                  [xy[0]-.02, xy[1], .1, .01], [xy[0],xy[1],0.,0.]])
                n.reference.native.refs = [poses]
                n.reference.native.times = [np.array([0.,.5,1.])]
                n.reference._arm_samples = Mock(return_value=np.array([n.joints[:6].copy()]))
                n.reference.status.return_value.update(native_phase=.65)
                n.terminal_alignment = dict(position_tolerance=.15, yaw_tolerance=.15,arm_tolerance=.12)
                if case=='passing_near_goal':
                    poses[1,0] += .4
                elif case=='wrong_pose':
                    poses[-1,2] = .5
                elif case=='earlier_gear':
                    n.reference.native.refs.append(poses)
                elif case=='arm_not_ready':
                    n.reference._arm_samples = Mock(return_value=np.array([n.joints[:6]+.4]))
                elif case=='moving':
                    n.reference.yaw_hold_speed = .02
                for elapsed in (0.,.14,.29,.45):
                    self.assertEqual(self.tick(elapsed,track_ids=(7,)), 'braking_for_new_obstacle_scan')
                self.feasible=True
                expected = 'command_delivered' if case=='inside' else 'obstacle_stop_retry_exhausted'
                self.assertEqual(self.tick(.73,track_ids=(7,)), expected)

    def test_extended_stop_expires_if_track_changes_or_scan_is_repeated(self):
        for change in ('changed_track', 'repeated_scan', 'new_pending_route', 'unsafe_brake'):
            with self.subTest(change=change):
                self.setUp()
                self.start_pass()
                for elapsed in (0., .15, .3, .45):
                    self.assertEqual(self.tick(elapsed, track_ids=(7,)), 'braking_for_new_obstacle_scan')
                if change == 'new_pending_route':
                    self.node.reference.pending = {}
                if change == 'unsafe_brake':
                    self.geometry_error = 'command_hold_or_braking_rejected_by_latest_state_or_map'
                if change == 'repeated_scan':
                    for elapsed in (.55,.68):
                        self.assertEqual(self.tick(elapsed, observed=100.45, track_ids=(7,)),
                                         'braking_for_new_obstacle_scan')
                    self.assertAlmostEqual(self.node.obstacle_stop_retry.deadline, 1.05)
                    state = self.tick(1.06, observed=100.45, track_ids=(7,))
                else:
                    state = self.tick(.66, track_ids=(8 if change == 'changed_track' else 7,))
                self.assertEqual(state, self.geometry_error or 'obstacle_stop_retry_exhausted')
                self.assertEqual(self.fault(), [True])

    def test_fresh_scan_required_to_resume_after_checked_stop(self):
        self.assertEqual(self.tick(0.), 'braking_for_new_obstacle_scan')
        np.testing.assert_allclose(self.node.arm_pub.publish.call_args.args[0].position, [.08]*6)
        self.feasible = True
        self.assertEqual(self.tick(.14, observed=100.), 'braking_for_new_obstacle_scan')
        self.assertEqual(self.fault(), [])
        for control in self.checked_controls:
            np.testing.assert_array_equal(control, np.zeros(8))
        self.assertEqual(self.tick(.28), 'command_delivered')
        self.assertEqual(self.node.base_pub.publish.call_args.args[0].linear.x, .02)
        self.assertEqual(self.fault(), [False])
        self.assertIsNone(self.node.obstacle_stop_retry)

    def test_new_blocked_scans_do_not_extend_grace_or_clear_asserted_fault(self):
        for elapsed in (0., .13, .29, .43, .58):
            self.assertEqual(self.tick(elapsed), 'braking_for_new_obstacle_scan')
            self.assertEqual(self.node.obstacle_stop_retry.deadline, .6)
        self.feasible = True
        arms = self.node.arm_pub.publish.call_count
        self.assertEqual(self.tick(.601), 'obstacle_stop_retry_exhausted')
        self.assertEqual(self.tick(.75), 'obstacle_stop_retry_exhausted')
        self.assertEqual(self.fault(), [True, True])
        self.assertEqual(self.node.arm_pub.publish.call_count, arms)
        self.node.reference.native.start += 1.
        self.assertEqual(self.tick(.89), 'command_delivered')
        self.assertEqual(self.fault(), [True, True, False])

    def test_safe_alongside_candidate_cannot_revive_an_already_expired_stop_window(self):
        self.assertEqual(self.tick(0.), 'braking_for_new_obstacle_scan')
        self.feasible = True
        self.selection = 'obstruction_arc'
        def pass_the_person(*args):
            result, info = self.solve(*args)
            info.update(selected_family='right',
                        base_obstruction_search=dict(hit_xy=[.7,.1],profile='alongside'))
            return result, info
        self.node.reference.plan = Mock(side_effect=pass_the_person)
        arm_count = self.node.arm_pub.publish.call_count
        self.assertEqual(self.tick(.601), 'obstacle_stop_retry_exhausted')
        self.node.reference.plan.assert_not_called()
        self.assertEqual(self.node.arm_pub.publish.call_count, arm_count)
        self.assertEqual(self.node.base_pub.publish.call_args.args[0].linear.x, 0.)
        self.assertEqual(self.fault(), [True])

    def test_safe_motion_started_on_new_scan_before_expiry_can_finish_its_delivery_checks(self):
        for selection in ('obstruction_arc', 'detour_rejoin', None):
            with self.subTest(selection=selection):
                self.setUp()
                self.assertEqual(self.tick(0.), 'braking_for_new_obstacle_scan')
                self.feasible = True
                guidance = dict(stage='pass_tail', track_id=42, target=[.8,.3])
                self.node.reference.pass_guidance_at = Mock(return_value=guidance)
                def detour(*args):
                    control, info = self.solve(*args)
                    info.update(selection=selection, selected_family='left', pass_guidance=guidance,
                                base_obstruction_search={'hit_xy':[.7, .1]})
                    if selection is None:
                        info.update(mode='nominal', base_obstruction_search={}, pass_guidance=None)
                    return control, info
                self.node.reference.plan.side_effect = detour
                wall = [.58]
                self.callback = lambda: wall.__setitem__(0, .62)
                self.assertEqual(self.tick(.58, wall_clock=lambda: wall[0]), 'command_delivered')
                self.assertIsNone(self.node.obstacle_stop_retry)
                self.assertEqual(self.fault(), [False])

    def test_interleaved_checked_yields_do_not_restart_blocked_route_timer(self):
        self.assertEqual(self.tick(0.), 'braking_for_new_obstacle_scan')
        for elapsed, feasible in ((.15, True), (.30, False), (.45, True)):
            self.feasible = feasible
            self.selection = 'obstruction_yield' if self.feasible else None
            self.assertEqual(self.tick(elapsed), 'braking_for_new_obstacle_scan')
            self.assertEqual(self.node.obstacle_stop_retry.deadline, .6)
            np.testing.assert_array_equal(self.checked_controls[-1], np.zeros(8))
        self.assertEqual(self.tick(.601), 'obstacle_stop_retry_exhausted')
        self.assertEqual(self.fault(), [True])

    def test_uncovered_or_unsafe_braking_escalates_same_cycle(self):
        for reason, status in (
            ('command_hold_or_braking_rejected_by_latest_state_or_map',
             'command_hold_or_braking_rejected_by_latest_state_or_map'),
            ('obstacle_forecast_too_short_for_braking', 'obstacle_stop_braking_not_covered'),
        ):
            with self.subTest(reason=reason):
                self.setUp()
                self.geometry_error = reason
                self.assertEqual(self.tick(0.), status)
                self.node.arm_pub.publish.assert_not_called()
                self.assertEqual(self.fault(), [True])
                self.assertEqual(self.tick(.12), 'obstacle_stop_retry_exhausted')

    def test_frozen_scan_or_expired_driver_still_escalates(self):
        for driver_refresh in (False, True):
            with self.subTest(driver_refresh=driver_refresh):
                self.setUp()
                self.assertEqual(self.tick(0.), 'braking_for_new_obstacle_scan')
                self.assertEqual(self.tick(.35, observed=100., refresh_driver=driver_refresh),
                    'collision_snapshot_unavailable' if driver_refresh else 'waiting_explicit_arm_enable_or_normal_status')
                self.assertEqual(self.tick(.61, observed=100., refresh_driver=driver_refresh),
                                 'obstacle_stop_retry_exhausted')
                self.assertEqual(self.fault(), [True])
                self.assertEqual(self.node.arm_pub.publish.call_count, 1)

    def test_hard_driver_stop_during_verified_brake(self):
        self.callback = lambda: self.fixture.feed(driver.message(100.001, stopped=True), now=100.001)
        self.assertEqual(self.tick(0.), 'arm_stop_latched')
        self.node.arm_pub.publish.assert_not_called()
        self.assertEqual(self.tick(.1, refresh_driver=False), 'arm_stop_latched')
        self.assertEqual(self.fault(), [True, True])

    def test_non_external_failures_and_standard_profile_escalate_immediately(self):
        for option in ('disabled', 'no_dynamic_points', 'invalid_joint_bounds', 'slow_planner_stop'):
            with self.subTest(option=option):
                self.setUp()
                if option == 'disabled':
                    self.node.bounded_obstacle_stop_retry_s = 0.
                if option == 'invalid_joint_bounds':
                    self.brake_bounds = False
                if option == 'slow_planner_stop':
                    self.node.safety_speed_limit = 0.
                self.assertEqual(self.tick(0., groups=option != 'no_dynamic_points'), 'no_feasible_candidate')
                self.assertEqual(self.fault(), [True])
                self.node.arm_pub.publish.assert_not_called()
                self.assertIsNone(self.node.obstacle_stop_retry)


if __name__ == '__main__':
    unittest.main()

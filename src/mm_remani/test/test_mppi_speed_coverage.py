"""Offline speed/forecast compatibility; imports ROS messages but starts no node.

The small robot isolates speed constraints from physical collision geometry.
Actual Snapshot queries retain the dynamic forecast's two-second boundary.
"""
from pathlib import Path
from dataclasses import replace
import sys
import unittest
from unittest.mock import patch

import numpy as np
import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE/'scripts'))
sys.path.insert(0, str(PACKAGE/'scripts'/'mppi'))
from active_arm_mppi import Snapshot, WholeBodyMPPI
from whole_body_mppi import base_command, checked_first_step


class ClearRobot:
    def body_spheres_batch(self, q, base):
        spheres = np.zeros((len(q), 1, 4))
        spheres[:, 0, :2] = base[:, :2]
        spheres[:, 0, 3] = .01
        return spheres

    def configuration_gaps_batch(self, q):
        return np.ones(len(q))


class SpeedCoverageTests(unittest.TestCase):
    def setUp(self):
        self.profile = yaml.safe_load((PACKAGE/'config'/'mppi.yaml').read_text())
        p = self.profile
        self.kernel = WholeBodyMPPI(ClearRobot(), p['base_limits'],
            ([-3.]*6, [3.]*6, p['arm_velocity'], p['arm_acceleration']), [],
            horizon=p['horizon'], step=1./p['rate_hz'], random_samples=0)

    def test_reference_and_delivered_speed_cover_remani(self):
        real = yaml.safe_load((PACKAGE/'config'/'real_speed.yaml').read_text())
        # The existing robot wheel radius is 0.07 m.
        remani_v = real['remani_planner_node']['mm']['mobile_base_max_wheel_omega']*.07
        self.assertAlmostEqual(remani_v, .2296)
        self.assertGreater(self.kernel.limits['vmax'], remani_v)
        self.assertGreater(self.kernel.limits['wheel_v'], remani_v)
        state = np.zeros(17)
        reference = np.c_[np.linspace(0., 2., 101), np.zeros((101, 2)),
                          np.full(101, remani_v)]
        self.assertAlmostEqual(self.kernel.guide(state, reference)[0], remani_v)
        controls, _ = self.kernel.proposals(state, reference, np.zeros(6))
        np.testing.assert_allclose(controls[0, :, 0], remani_v, atol=1e-12)
        for sign in (-1., 1.):
            v, w = base_command([sign, 0.], self.kernel.limits)
            self.assertAlmostEqual(v, sign*.25)
            self.assertEqual(w, 0.)
        self.assertEqual(self.kernel.limits['wmax'], .35)
        self.assertEqual(self.kernel.limits['accel'], .25)
        self.assertEqual(self.kernel.limits['angular_accel'], .80)
        self.assertEqual(self.kernel.limits['wheel_a'], .2975)
        self.assertEqual(self.profile['rate_hz'], 10.)
        self.assertEqual(self.profile['arm_velocity'], [.15]*6)
        self.assertEqual(self.profile['arm_acceleration'], [.35]*6)

    def test_all_bounded_base_states_fit_dynamic_forecast_after_braking(self):
        k = self.kernel
        self.assertEqual(k.H, 5)
        h = k.limits['track']/2
        states = []
        for v in np.linspace(-k.limits['vmax'], k.limits['vmax'], 17):
            for w in np.linspace(-k.limits['wmax'], k.limits['wmax'], 17):
                if max(abs(v-h*w), abs(v+h*w)) <= k.limits['wheel_v']+1e-12:
                    state = np.zeros(17)
                    state[3:5] = v, w
                    states.append(state)
        z = np.asarray(states)
        controls = np.zeros((len(z), 8))
        controls[:, :2] = z[:, 3:5]
        # Include steady bounded arm velocities in the stopping witness.
        z[:, 11:17] = .15
        controls[:, 2:] = .15
        for _ in range(2*k.H):
            z = k.advance(z, controls, k.dt/2)
        stopped = np.zeros(len(z), dtype=bool)
        tail_s = np.zeros(len(z))
        checked, elapsed = [], []
        for j in range(40):
            z = k.advance(z, np.zeros_like(controls), k.dt/2)
            active = ~stopped
            checked.append(z[active].copy())
            elapsed.extend([k.H*k.dt+(j+1)*k.dt/2]*int(active.sum()))
            quiet = ((np.max(np.abs(z[:, 3:5]), axis=1) < .003) &
                     (np.max(np.abs(z[:, 11:17]), axis=1) < .003))
            tail_s[quiet & ~stopped] = (j+1)*k.dt/2
            stopped |= quiet
            if stopped.all():
                break
        self.assertTrue(stopped.all())
        self.assertAlmostEqual(float(tail_s.max()), 1.10)
        max_age = .35+k.H*k.dt+float(tail_s.max())
        self.assertLessEqual(max_age, 2.)
        # Use real-sized ROS epochs: float quantization is ~0.24 microseconds.
        now = 1794440000.
        shape = (64, 64, 4)
        header = np.zeros(32)
        header[:2] = 3., 1.
        header[3:5] = now-.35, 1.
        header[5:8], header[8:11], header[11] = shape, [-1.6, -1.6, -.1], .05
        header[12:17] = 47, 1, 1, .35, 2.
        header[18:21], header[28] = [now-.35, 1., 1.], 1.
        wire = np.r_[header, np.zeros(47*7), [5., 5., 0., 0., 0., 0., 1.],
                     np.ones(int(np.prod(shape)))]
        snapshot = Snapshot.decode(wire)
        checked = np.concatenate(checked)
        times = now+np.asarray(elapsed)
        self.assertLessEqual(float(np.max(times-snapshot.header[18])), 2.+1e-6)
        gaps, _ = snapshot.query(k.spheres(checked), times)
        self.assertTrue((gaps >= 0.).all(), 'Bounded braking must stay inside the dynamic forecast')
        outside, _ = snapshot.query(k.spheres(checked[:1]),
                                    np.array([snapshot.header[18]+2.05]))
        self.assertLess(outside[0], -100., 'Forecast overrun must still reject')

    def test_pedestrian_endpoint_in_preview_and_strict_command_braking(self):
        source = 100.
        header = np.zeros(32)
        header[:5] = [3., 1., 1., source, 1.]
        header[5:8], header[8:11], header[11] = (96, 40, 8), [-1., -1., -.2], .05
        header[12:17] = [1., 1., 1., .4, 1.5]
        header[17:21], header[28] = [source, source, 1., 1.], 1.
        # A surface point initially at x=0, moving at one metre per second.
        wire = np.r_[header, np.zeros(7), [0., 0., 0., 1., 0., 0., 1.], np.full(96*40*8, 5.)]
        observed = Snapshot.decode(wire)
        preview = replace(observed, hold_obstacle_endpoint_in_preview=True)
        sphere = np.array([[[1.5, 0., 0., .03]]])
        self.assertLess(preview.query(sphere, [source+3.])[0][0], 0.)
        self.assertLess(observed.query(sphere, [source+3.])[0][0], -100.)
        sphere[0, 0, 0] = 3.
        self.assertGreater(preview.query(sphere, [source+3.])[0][0], 1.)
        self.assertFalse(observed.fresh(source+.41))

        # Isolate stopping time from obstacle distance. A fresh but older scan
        # can certify a slow command while rejecting a fast one with a long tail.
        wire[32+7:32+7+3] = [9., 9., 0.]
        observed = Snapshot.decode(wire)
        state = np.zeros(17)
        self.assertTrue(np.isfinite(checked_first_step(
            self.kernel, state, np.zeros(8), observed, source+.39)).all())
        state[3] = self.kernel.limits['vmax']
        controls = np.zeros(8)
        controls[0] = state[3]
        with self.assertRaisesRegex(ValueError, 'braking_rejected'):
            checked_first_step(self.kernel, state, controls, observed, source+.39)
        timing = {}
        with self.assertRaisesRegex(ValueError, 'obstacle_forecast_too_short_for_braking'):
            checked_first_step(self.kernel, state, controls, observed, source+.39, forecast_timing=timing)
        self.assertGreater(timing['lease_and_brake_s'] + .39, 1.5)

    def test_only_preview_uses_endpoint_and_expired_stop_witness_cannot_send(self):
        import test_mppi_execution_gate as gate
        from scipy.spatial import cKDTree

        fixture = gate.ExecutionDeliveryTests(methodName='runTest')
        fixture.setUp()
        node = fixture.node
        fixture.feed(gate.message(100.))
        node.hold_obstacle_endpoint_in_preview = True
        header = np.zeros(32)
        header[[3, 4, 15, 16, 18, 19, 28]] = [100., 1., .4, 1.5, 100., 1., 1.]
        node.snapshot = Snapshot(header, np.ones((2, 2, 2)), [(np.zeros(3), cKDTree([[3., 3., 0.]]))])

        def final_check(kernel, state, command, snapshot, now, *, forecast_timing):
            self.assertIs(snapshot, node.snapshot)
            self.assertFalse(snapshot.hold_obstacle_endpoint_in_preview)
            forecast_timing['forecast_latest_delivery'] = now + .002
            fixture.now += .003
            return fixture.checked

        with patch('whole_body_mppi.rospy.get_time', side_effect=lambda: fixture.now), \
                patch('whole_body_mppi.checked_first_step', side_effect=final_check):
            node.cycle()
        preview = node.reference.plan.call_args.args[3]
        self.assertTrue(preview.hold_obstacle_endpoint_in_preview)
        self.assertIs(preview.distance, node.snapshot.distance)
        fixture.assert_no_motion_delivery()
        self.assertIn('obstacle_forecast_too_short_for_braking', node.info_pub.publish.call_args.args[0].data)


if __name__ == '__main__':
    unittest.main()

"""Rejoining a paused native curve from beyond its frozen phase, through adapter.plan."""
import unittest

import numpy as np

import test_mppi_native_phase as phases
import test_mppi_timed_guidance as timed


class ForwardCaptureTests(unittest.TestCase):
    def setup_route(self, gear=1):
        _, kernel = timed.ready(gear, curve=False)
        kernel.model.fixed_spheres = np.array([[0., 0., 0., .2]])
        adapter = timed.NativeReferenceAdapter(kernel,kernel,continue_observed_detour=True)
        adapter.feed_goal(phases.goal(),10.01)
        first = phases.trajectory(x=.8, gear=gear)
        first.trajectory[0].duration = 11.
        adapter.feed_trajectory(first, 10.12)
        state = np.zeros(17)
        state[:2] = [.8+gear*1.35, -1.11]
        return adapter, kernel, state

    def test_missing_pass_rejoins_ahead_on_the_measured_gear_without_advancing_clock(self):
        for gear in (1, -1):
            adapter, kernel, state = self.setup_route(gear)
            result, info = timed.run(adapter,state,0.)
            self.assertIsNone(adapter.delivered_pass)
            self.assertEqual(info['selection'],'forward_capture')
            self.assertEqual(info['native_phase'], .4)
            self.assertEqual(adapter.progress[1:], (.4, 0.))
            timed_xy = np.array(info['native_base_samples'])[:, :2]
            np.testing.assert_allclose(timed_xy, np.tile([.8+gear*.08,0.],(kernel.H+1,1)))
            np.testing.assert_allclose(info['native_arm_sample_phases'],.4)
            targets = np.array(info['base_obstruction_search']['targets'])
            self.assertTrue(np.all(gear*(targets[:,0]-state[0]) > 0.))
            self.assertAlmostEqual(targets[0,1], 0.)
            self.assertTrue(np.all(gear*result[0][:,0] >= 0.))
            self.assertGreater(gear*(result[1][-1,0]-state[0]),0.)
            self.assertGreater(result[1][-1,1],state[1])
            self.assertLess(np.max(abs(result[1][:,2])),np.pi/2)

    def test_guide_and_proposals_drop_previous_rearward_seed(self):
        adapter, kernel, state = self.setup_route()
        timed.run(adapter,state,0.)
        tracking, ref = kernel.tracking_received, kernel.reference_received
        kernel.previous = np.tile([-1.,1.,0.,0.,0.,0.,0.,0.],(kernel.H,1))
        scalar = kernel.guide(state,ref,tracking=tracking)
        controls, _ = kernel.proposals(state,ref,state[5:11],tracking=tracking)
        np.testing.assert_allclose(scalar,controls[0,0,:2])
        self.assertGreater(scalar[0],0.)
        self.assertTrue(np.all(controls[:,:,0] >= 0.))
        np.testing.assert_array_equal(controls[-1,:,:2],0.)

    def test_short_remaining_runway_keeps_endpoint_if_it_is_in_front_of_the_base(self):
        adapter, _, state = self.setup_route()
        state[:3] = [2.80,-.70,np.deg2rad(50.)]
        result, info = timed.run(adapter,state,0.)
        np.testing.assert_allclose(info['base_obstruction_search']['targets'][0],[3.,0.])
        self.assertGreater(result[1][-1,1],state[1])
        state[:3] = [2.99,-.025,np.deg2rad(55.)]
        result, info = timed.run(adapter,state,0.)
        self.assertEqual(info['selection'],'forward_capture')
        self.assertEqual(result[0][0,0],0.)
        self.assertLess(result[0][0,1],0.)
        self.assertEqual(info['native_phase'],.4)

    def test_current_gear_endpoint_cannot_authorize_motion_into_next_block(self):
        adapter, _, state = self.setup_route()
        adapter.feed_trajectory(phases.trajectory(ident=2,x=3.,gear=-1),10.14)
        state[0] = 3.02
        result, info = timed.run(adapter,state,0.)
        self.assertEqual(info['native_gear_block'],0)
        self.assertEqual(info['selection'],'forward_capture_wait')
        np.testing.assert_array_equal(result[0],0.)

    def test_previous_retreat_brakes_before_forward_capture(self):
        adapter, kernel, state = self.setup_route()
        kernel.last_published_base = (19.96,(-.08,.2))
        state[3] = -.04
        result, info = timed.run(adapter,state,0.)
        self.assertEqual(info['selection'],'forward_capture')
        np.testing.assert_array_equal(result[0][0,:2],0.)
        self.assertTrue(np.all(result[0][:,0] >= 0.))
        self.assertGreater(result[0][-1,0],0.)

    def test_blocked_moving_options_choose_checked_brake_and_reject_unsafe_brake(self):
        adapter, _, state = self.setup_route()
        class Wall:
            def query(self, spheres, times):
                # All moving paths hit this half-space; a parked body is clear.
                return state[0]+.0001-spheres[:,0,0],np.zeros(len(times))
        result, info = timed.run(adapter,state,0.,scene=Wall())
        self.assertEqual(info['selection'],'forward_capture_wait')
        self.assertEqual(info['feasible'],1)
        np.testing.assert_array_equal(result[0],0.)
        result, info = timed.run(adapter,state,0.,scene=timed.Scene(-.1))
        self.assertIsNone(result)
        self.assertEqual(info['feasible'],0)

    def test_blocked_lane_return_can_continue_parallel(self):
        adapter, _, state = self.setup_route()
        class LaneEdge:
            def query(self, spheres, times):
                return state[1]+.000001-spheres[:,0,1],np.zeros(len(times))
        result, info = timed.run(adapter,state,0.,scene=LaneEdge())
        self.assertEqual(info['selection'],'forward_capture')
        self.assertGreater(result[1][-1,0],state[0])
        np.testing.assert_allclose(result[1][:,1],state[1])

    def test_resumed_clock_uses_timed_reference_and_hard_zero_holds(self):
        adapter, _, state = self.setup_route()
        adapter.base_speed_limit = 0.
        result, info = timed.run(adapter,state,0.)
        self.assertEqual(info['selection'],'forward_capture_wait')
        np.testing.assert_array_equal(result[0],0.)
        self.assertIsNone(adapter.forward_capture_targets(state,0,.4,1.,[.88,0.]))

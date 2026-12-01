"""Exact geometry reuse and lifetime checks; no ROS, devices or network."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE/'scripts/mppi'))
from active_arm_model import PiperArmModel
from active_arm_mppi import WholeBodyMPPI, reuse_plan_geometry


class RecordingMap:
    def __init__(self):
        self.calls = []

    def query(self, spheres, times):
        self.calls.append((spheres.copy(), np.asarray(times).copy()))
        # One fixed external plane: every sample and sphere contributes.
        distance = .65-spheres[:, :, 0]-spheres[:, :, 3]
        return distance.min(axis=1), np.maximum(.08-distance, 0.).sum(axis=1)


class GeometryReuseTests(unittest.TestCase):
    def setUp(self):
        params = {}
        directory = PACKAGE.parent/'mm_remani_planner/plan_manage/config'
        for name in ('piper_param.yaml', 'remani_planner_param.yaml', 'fixed_collision_spheres_b.yaml'):
            for group, value in yaml.safe_load((directory/name).read_text()).items():
                if isinstance(value, dict): params.setdefault(group, {}).update(value)
                else: params[group] = value
        self.model = PiperArmModel.from_parameters(params)
        self.config = yaml.safe_load((PACKAGE/'config/mppi.yaml').read_text())
        self.kernel = WholeBodyMPPI(self.model, self.config['base_limits'],
            (self.model.lower, self.model.upper, self.config['arm_velocity'], self.config['arm_acceleration']),
            [], horizon=6, step=.1, random_samples=0)
        self.state = np.r_[np.zeros(5), [0., .521, -1.049, 0., .947, 0.], np.zeros(6)]

    def test_world_spheres_and_all_configuration_gaps_are_unchanged(self):
        states = np.tile(self.state, (9, 1))
        states[:, :3] = np.random.RandomState(4).uniform(-1., 1., (9, 3))
        states[::3, 5:11] = np.deg2rad([-2.447, -1.909, .943, 5.992, 26.168, -5.879])
        states[1::3, 5:11] = [0., 1., 0., 0., 1., 0.]
        expected_spheres = self.kernel.spheres(states)
        expected_gap = self.kernel.configuration_gap(expected_spheres, states[:, 5:11])
        spheres, gap = self.kernel.collision_geometry(states)
        np.testing.assert_array_equal(spheres, expected_spheres)
        np.testing.assert_array_equal(gap, expected_gap)

    def test_evaluate_keeps_world_queries_times_costs_and_validity(self):
        controls = np.zeros((3, self.kernel.H, 8))
        controls[:, :, 0] = np.array([.15, -.1, 0.])[:, None]
        controls[:, :, 1] = np.array([.2, -.2, 0.])[:, None]
        controls[:, :, 3] = .08
        reference = np.array([[0., 0., 0., .15], [1., 0., 0., .15]])
        old_map, new_map = RecordingMap(), RecordingMap()
        def original_geometry(states):
            spheres = self.kernel.spheres(states)
            return spheres, self.kernel.configuration_gap(spheres, states[:, 5:11])
        with patch.object(self.kernel, 'collision_geometry', side_effect=original_geometry):
            before = self.kernel.evaluate(self.state, controls, reference, self.state[5:11], old_map, 10.)
            diagnostics = self.kernel.last_evaluation_diagnostics.copy()
        after = self.kernel.evaluate(self.state, controls, reference, self.state[5:11], new_map, 10.)
        for left, right in zip(before, after): np.testing.assert_array_equal(left, right)
        self.assertEqual(diagnostics, self.kernel.last_evaluation_diagnostics)
        for old, new in zip(old_map.calls[0], new_map.calls[0]): np.testing.assert_array_equal(old, new)

    def test_cache_reuses_only_exact_q_during_one_plan_and_clears_on_error(self):
        states = np.tile(self.state, (3, 1))
        moved = states.copy(); moved[:, :3] = [.3, -.1, .7]
        @reuse_plan_geometry
        def run(kernel, fail=False):
            first = kernel.collision_geometry(states)
            second = kernel.collision_geometry(moved)
            self.assertFalse(np.array_equal(first[0], second[0]))
            np.testing.assert_array_equal(first[1], second[1])
            if fail: raise RuntimeError('test failure after reuse')
        with patch.object(self.model, '_configuration_geometry_batch', wraps=self.model._configuration_geometry_batch) as build:
            run(self.kernel)
            self.assertEqual(build.call_count, 1)
            self.assertIsNone(self.kernel._plan_geometry_cache)
            self.assertFalse(self.kernel._plan_geometry_active)
            with self.assertRaisesRegex(RuntimeError, 'test failure'): run(self.kernel, True)
            self.assertEqual(build.call_count, 2)
            self.assertIsNone(self.kernel._plan_geometry_cache)
            self.assertFalse(self.kernel._plan_geometry_active)
            # A subsequent direct evaluation cannot reuse the previous plan.
            before = self.kernel.collision_geometry(states)[1]
            self.model.ground_clearance += 1.
            after = self.kernel.collision_geometry(states)[1]
            self.assertEqual(build.call_count, 4)
            self.assertTrue(np.all(after < before))

    def test_models_without_rigid_geometry_interface_keep_original_path(self):
        class SyntheticModel:
            def body_spheres_batch(self, q, base):
                return np.c_[q[:, :3]+base**2, np.full(len(q), .1)][:, None]
            def configuration_gaps_batch(self, q):
                return np.sum(q, axis=1)
        self.kernel.model = SyntheticModel()
        states = np.tile(self.state, (2, 1)); states[1, :3] = [.2, .3, .4]
        spheres, gap = self.kernel.collision_geometry(states)
        np.testing.assert_array_equal(spheres, self.kernel.spheres(states))
        np.testing.assert_array_equal(gap, self.kernel.configuration_gap(spheres, states[:, 5:11]))

    def test_native_integration_limit_cache_is_scoped_and_refreshes_between_plans(self):
        if self.kernel._legacy_native is None:
            self.skipTest('native velocity integrator not built')
        command = np.r_[.2, .3, np.full(6, .1)]
        parameters = []
        @reuse_plan_geometry
        def run(kernel):
            first = kernel.advance(self.state, command)
            params = kernel._plan_velocity_parameters
            second = kernel.advance(first, command)
            self.assertIs(params, kernel._plan_velocity_parameters)
            parameters.append(params)
            expected = kernel._advance_legacy_numpy(self.state, command, kernel.dt)
            expected = kernel._advance_legacy_numpy(expected, command, kernel.dt)
            np.testing.assert_allclose(second, expected, rtol=0., atol=1e-12)
            return second
        before = run(self.kernel)
        self.assertIsNone(self.kernel._plan_velocity_parameters)
        self.kernel.limits['accel'] = .01
        self.kernel.amax = np.full(6, .01)
        after = run(self.kernel)
        self.assertIsNone(self.kernel._plan_velocity_parameters)
        self.assertIsNot(parameters[0], parameters[1])
        self.assertLess(after[3], before[3])
        self.assertLess(after[11], before[11])


if __name__ == '__main__':
    unittest.main()

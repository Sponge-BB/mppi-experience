"""Integration checks for the experimental candidate, using the rolling-obstacle fixture."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

work = Path(__file__).resolve().parents[1]
scripts = Path(os.environ.get("ISO_MPPI", work / "fast/src/mm_remani/scripts")).resolve()
sys.path.insert(0, str(scripts / "mppi"))
import active_arm_mppi
sys.path.insert(0, str(work.parents[1] / "src/mm_remani/test"))
import test_mppi_rolling_detour as rolling


class MeasuredCrossingTests(unittest.TestCase):
    def setUp(self):
        self.fixture = rolling.RollingDetourTests()
        self.fixture.setUp()
        self.ctx, self.scene = self.fixture.matched_approach(.80, -.22, .30, 0.)
        self.kernel = self.fixture.planner

    def solve(self, trans=0.3, longitudinal=0., moved=True, forbid_pace=False):
        points = np.array([[.80, y, z] for y in np.linspace(-.22,.08,9) for z in [0.,.12,.26]])
        vel = np.array([longitudinal, trans, 0.])
        chosen = []
        evaluate = self.kernel.evaluate
        def check(*args, **kwargs):
            cost, ok, gap, states = evaluate(*args, **kwargs)
            if forbid_pace and len(ok)==1:
                ok[:] = False
            return cost, ok, gap, states
        with patch.object(self.kernel, "evaluate", side_effect=check):
            for t in [100., 100.15, 100.30]:
                xy = (t-100.) * vel if moved else np.zeros(3)
                self.scene.header[[3,18]] = t
                self.scene.groups = [(vel,cKDTree(points + xy))]
                self.ctx['base_obstruction'] = np.array([.80,-.12]) + xy[:2]
                _, info = self.kernel.obstruction_arcs(
                    self.fixture.state, self.fixture.reference, self.fixture.state[5:11],
                    self.scene, t, self.ctx)
                chosen.append(info.get('selection'))
        return chosen

    def test_two_measured_displacements_needed_before_pacing(self):
        result = self.solve()
        self.assertNotIn('crossing_pace', result[:2])
        self.assertEqual(result[-1], 'crossing_pace')

    def test_stationary_obstacle_or_unsupported_velocity(self):
        self.assertNotIn('crossing_pace', self.solve(trans=0.))
        self.assertNotIn('crossing_pace', self.solve(moved=False))

    def test_head_on_retains_normal_search(self):
        self.assertNotIn('crossing_pace', self.solve(trans=.02, longitudinal=-.3))

    def test_failed_full_sweep_falls_back(self):
        self.assertNotIn('crossing_pace', self.solve(forbid_pace=True))


if __name__ == '__main__':
    unittest.main()

"""A validated candidate can leave before optional refinement spends the command deadline."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'/'mppi'))
from active_arm_mppi import WholeBodyMPPI


class SearchBudgetTests(unittest.TestCase):
    def run_solve(self, batches, deadline=.124):
        # The planner's clock and feasibility checks are controlled separately:
        # the chosen trajectory must be one of the exact evaluated sequences.
        model = WholeBodyMPPI(None, {}, ([-1.]*6, [1.]*6, [1.]*6, [1.]*6),
                              [], horizon=2, random_samples=2)
        clock = [0.]
        visited = []
        expected = []
        reference = np.zeros((3,4))
        def proposals(state, ref, arm, base_modes=None, tracking=None):
            actions = np.zeros((2,2,8))
            actions[1,:,0] = .08
            return actions, [(0,0),(1,0)]

        def evaluate(state, actions, *args, **kwargs):
            stage = len(visited)
            duration, flags = batches[stage]
            self.assertEqual(len(actions), len(flags))
            clock[0] += duration
            visited.append(actions.copy())
            flags = np.array(flags)
            gaps = np.where(flags,.04,-.04)
            model.last_external_gaps = gaps
            model.last_evaluation_diagnostics = {}
            paths = np.zeros((len(actions),3,17))
            for index in np.flatnonzero(flags):
                expected.append(actions[index].copy())
            return np.arange(len(actions),dtype=float), flags, gaps, paths

        with patch.object(model,'proposals',side_effect=proposals), \
                patch.object(model,'evaluate',side_effect=evaluate), \
                patch('active_arm_mppi.time.monotonic',side_effect=lambda:clock[0]):
            outcome, info = model.plan(np.zeros(17),reference,np.zeros(6),None,0.,
                                       tracking={'refinement_deadline':deadline})
        if outcome is not None:
            self.assertTrue(any(np.array_equal(outcome[0],tested) for tested in expected))
        return outcome, info, visited

    def test_checked_structured_candidate_skips_optional_work_near_cutoff(self):
        _, info, attempted = self.run_solve([(.055,[False,False]),(.046,[False,True])])
        self.assertEqual(len(attempted),2)
        self.assertEqual(info['search_budget_stop'],'after_structured')
        self.assertEqual((info['feasible'],info['candidates']),(1,2))

    def test_first_safe_random_candidate_can_leave_without_mean(self):
        _, info, attempted = self.run_solve([
            (.055,[False,False]),(.038,[False,False]),(.021,[False,True])])
        self.assertEqual(len(attempted),3)
        self.assertEqual(info['search_budget_stop'],'after_random')
        self.assertEqual((info['feasible'],info['candidates']),(1,4))

    def test_no_verified_candidate_at_cutoff_never_becomes_motion(self):
        outcome, info, attempted = self.run_solve([(.061,[False,False]),(.064,[False,False])])
        self.assertIsNone(outcome)
        self.assertEqual(len(attempted),2)
        self.assertEqual(info['search_budget_stop'],'before_random')

    def test_sufficient_time_preserves_full_search_and_validated_mean(self):
        _, info, attempted = self.run_solve([
            (.015,[False,False]),(.023,[False,True]),(.010,[False,True]),(.005,[True])])
        self.assertEqual(len(attempted),4)
        self.assertNotIn('search_budget_stop',info)
        self.assertEqual((info['feasible'],info['candidates']),(2,5))

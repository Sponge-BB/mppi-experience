"""Conservative dynamic-query pruning versus all-pairs distances; no ROS."""
from pathlib import Path
from dataclasses import replace
import sys
import unittest

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/mppi'))
from active_arm_mppi import Snapshot


def exhaustive(snapshot, spheres, times):
    h = snapshot.header
    points = spheres[..., :3]
    f = (points-h[8:11])/h[11]-.5
    inside = np.all((f >= 0) & (f < np.array(snapshot.distance.shape)-1), axis=-1)
    distances = map_coordinates(snapshot.distance, np.moveaxis(f, -1, 0),
                                order=1, prefilter=False, mode='nearest')
    distances = np.where(inside, distances, -1e3)
    age = np.broadcast_to(np.asarray(times)-h[18], spheres.shape[:-2])
    if snapshot.groups:
        distances = np.where(((age >= -.05) & (age <= h[16]+1e-9))[..., None], distances, -1e3)
    future = np.maximum(age, 0.)
    margin = h[25]+h[26]*future+.5*h[27]*future**2
    for velocity, tree in snapshot.groups:
        moved = points-future[..., None, None]*velocity
        difference = moved[..., None, :]-tree.data
        nearest = np.min(np.sqrt(np.sum(difference*difference, axis=-1)), axis=-1)
        distances = np.minimum(distances, nearest-margin[..., None])
    radii = spheres[..., 3].copy(); radii[..., :47] += h[11]
    return np.min(distances-radii, axis=-1), np.sum(np.maximum(0., radii+.08-distances)**3, axis=-1)*180.


class CountingTree:
    def __init__(self, points):
        self.tree = cKDTree(points)
        self.data, self.mins, self.maxes = self.tree.data, self.tree.mins, self.tree.maxes
        self.queried = 0

    def query(self, points, **kwargs):
        self.queried += len(points)
        return self.tree.query(points, **kwargs)


class DynamicQueryTests(unittest.TestCase):
    def test_moving_preview_holds_endpoint_margin_and_stationary_scans_keep_dwell(self):
        def observe(stamp, previous=None, speed=0., x=0., track_id=12, observed=True,
                    surface=False, y_shift=0.):
            h = np.zeros(32)
            h[:5] = [3., 1., 1., stamp, 1.]
            h[5:12] = [32., 32., 8., -1., -1., -.2, .1]
            ys = [0., .11, .23, .34] if surface else [0.]
            h[12:21] = [1., len(ys) if observed else 0, 1., .4, 1.5, stamp, stamp, 1., 1.]
            h[25:29] = [.03, .25, .1, 1.]
            points = np.ravel([[x, y+y_shift, 0., speed, 0., 0., track_id] for y in ys]) if observed else []
            return Snapshot.decode(np.r_[h, np.zeros(7), points, np.full(32*32*8, 10.)], previous)

        sphere = np.array([[1.6, 0., 0., .05]])
        def gap(snapshot, ahead, preview=True):
            return replace(snapshot, hold_obstacle_endpoint_in_preview=preview).query(
                sphere, snapshot.header[18] + ahead)[0]

        seen = observe(100.)
        duplicate = observe(100., seen)
        self.assertAlmostEqual(gap(seen, 3.), gap(duplicate, 3.))
        tail_gaps = [gap(seen, 3.)]
        for stamp in [100.1, 100.2, 100.31]:
            seen = observe(stamp, seen)
            tail_gaps.append(gap(seen, 3.))
        self.assertTrue(np.all(np.diff(tail_gaps) > 0.))
        self.assertAlmostEqual(gap(seen, 3.), gap(seen, 1.5))
        for t in (0., .8, 1.5):
            self.assertAlmostEqual(gap(seen, t), gap(seen, t, preview=False))
        self.assertLess(gap(seen, 3., preview=False), -100.)
        self.assertFalse(seen.fresh(100.72))

        # A moving report holds both its position and uncertainty at the trusted endpoint.
        moving = observe(100.41, seen, speed=.2)
        self.assertAlmostEqual(gap(moving, 3.), 1.6 - .2*1.5 - .15 - (.03+.25*1.5+.05*1.5**2))
        self.assertAlmostEqual(gap(moving, 4.05), gap(moving, 1.5))
        self.assertLess(gap(moving, 1.51, preview=False), -100.)
        for restarting in (observe(100.51, moving), observe(100.41, seen, x=.12),
                           observe(101., seen), observe(100.41, seen, track_id=13),
                           observe(100.51, observe(100.41, seen, observed=False))):
            self.assertLess(gap(restarting, 3.), gap(restarting, 1.5) - .3)

        settled = None
        for stamp in (100., 100.1, 100.2, 100.31):
            settled = observe(stamp, settled, surface=True)
        # A 34cm wide target whose surface shifts 12cm still overlaps the
        # former footprint. Its stale zero velocity must lose stationary credit.
        shifted = observe(100.41, settled, surface=True, y_shift=.12)
        self.assertFalse(shifted.confirmed_single_stationary_track(12))
        self.assertEqual(shifted.stationary_preview_weight[12], 0.)
        flicker = observe(100.41, settled, speed=.1, surface=True)
        self.assertAlmostEqual(gap(flicker, 3.), gap(flicker, 1.5))
        crawling = observe(100.41, settled, speed=.005, surface=True)
        self.assertAlmostEqual(gap(crawling, 3.), gap(crawling, 1.5))
        flicker = observe(100.51, flicker, speed=.16, surface=True)
        restored = observe(100.61, flicker, surface=True)
        self.assertTrue(restored.confirmed_single_stationary_track(12))
        self.assertAlmostEqual(gap(restored, 3.), gap(observe(100.61, surface=True), 3.))
        recovering = observe(100.71, restored, surface=True)
        self.assertGreater(gap(recovering, 3.), gap(restored, 3.))
        self.assertLess(gap(recovering, 3.), gap(recovering, 1.5))
        for still_moving in (observe(100.41, settled, speed=.5, surface=True),
                             observe(100.41, settled, speed=.10, x=.04, surface=True),
                             observe(100.61, flicker, speed=.10, surface=True)):
            # Fast onset, a translated surface, or a persistent motion report
            # requires a full new dwell even if a subsequent scan says zero.
            new_stop = observe(still_moving.header[18]+.1, still_moving, surface=True)
            self.assertLess(gap(new_stop, 3.), gap(new_stop, 1.5) - .3)

    def test_stationary_preview_uses_distinct_scans_and_independent_tracks(self):
        def scan(stamp, rows, prev=None, full=False):
            h = np.zeros(32)
            h[:5] = [3., 1., 1., stamp, 1.]
            h[5:12] = [4., 4., 4., -.4, -.4, -.4, .2]
            h[12:21] = [1., len(rows), 1., .4, 1.5, 100., stamp, 1., full]
            h[25:29] = [.03, .25, .1, 1.]
            return Snapshot.decode(np.r_[h, np.zeros(7), np.ravel(rows),
                                         np.ones(64) if full else []], prev)

        a = [0., 0., 0., 0., 0., 0., 3.]
        b = [.3, 0., 0., 0., 0., 0., 4.]
        seen = scan(100., [a, b], full=True)
        # One late scan must not accumulate several scans' worth of evidence.
        second = scan(100.35, [a, b], seen)
        self.assertIs(seen.distance, second.distance)
        self.assertAlmostEqual(second.stationary_preview_weight[3], 1./3.)
        duplicate = scan(100.35, [a, b], second, full=True)
        self.assertEqual(second.stationary_preview_weight, duplicate.stationary_preview_weight)
        moving_b = b.copy()
        moving_b[3] = .01
        third = scan(100.45, [a, moving_b], duplicate)
        self.assertAlmostEqual(third.stationary_preview_weight[3], 2./3.)
        self.assertNotIn(4, third.stationary_preview_weight)
        fourth = scan(100.55, [b], third)
        self.assertEqual(fourth.stationary_preview_weight, {4: 0.})
        lost = scan(101.1, [a, b], fourth)
        self.assertEqual(lost.stationary_preview_weight, {3: 0., 4: 0.})
        ambiguous_b = b.copy()
        ambiguous_b[3] = .1
        ambiguous = scan(101.2, [a, b, ambiguous_b], lost)
        self.assertAlmostEqual(ambiguous.stationary_preview_weight[3], 1./3.)
        self.assertNotIn(4, ambiguous.stationary_preview_weight)
        anonymous = a.copy()
        anonymous[-1] = 0.
        self.assertFalse(scan(101.2, [anonymous],lost).stationary_preview_weight)

    def test_viewpoint_resampling_and_slow_coherent_translation(self):
        # Same planar box viewed from a slightly different angle. The points
        # across the surface moved by half the sampling pitch; the sides held.
        x, z = np.meshgrid(np.arange(9)*.04, [.1, .3, .5])
        original = np.column_stack((x.ravel(), np.zeros(x.size), z.ravel()))
        observed = original.copy()
        interior = (observed[:, 0] > 0.) & (observed[:, 0] < .32)
        observed[interior, 0] += .019
        self.assertTrue(Snapshot._same_observed_surface(cKDTree(original), cKDTree(observed), .05))
        # At 0.11 m/s a rigid object moves just 11 mm in one 10 Hz scan.
        translated = observed + [.011, 0., 0.]
        self.assertFalse(Snapshot._same_observed_surface(cKDTree(original), cKDTree(translated), .05))

    def test_dropping_one_face_of_a_long_stationary_obstacle(self):
        x, z = np.meshgrid(np.linspace(0., .4, 11), np.linspace(.2, 1.2, 21))
        face = np.column_stack((x.ravel(), np.zeros(x.size), z.ravel()))
        end = face[:, [1, 0, 2]].copy()
        initial = np.vstack((face, end))
        angle = .42
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        for points in (initial, face):
            points[:, :2] = points[:, :2] @ rotation.T

        def observe(stamp, points, previous=None, speed=0., ident=3):
            h = np.zeros(32)
            h[:5] = [3., 1., 1., stamp, 1.]
            h[5:12] = [4., 4., 4., 0., 0., 0., .05]
            h[12:21] = [1., len(points), 1., .4, 1.5, stamp, stamp, 1., 1.]
            h[25:29] = [.03, .25, .1, 1.]
            dynamic = np.column_stack((points, np.tile([speed, 0., 0., ident], (len(points), 1))))
            return Snapshot.decode(np.r_[h, np.zeros(7), dynamic.ravel(), np.ones(64)], previous)

        settled = None
        for i in range(18):
            settled = observe(100.+i*.1, initial, settled)
        flicker = observe(101.8, face, settled, speed=.25)
        self.assertNotIn(3, flicker.stationary_since)
        self.assertIn(3, flicker.stationary_interruptions)
        flicker = observe(101.9, face, flicker, speed=.19)
        self.assertNotIn(3, flicker.stationary_since)
        restored = observe(102., face, flicker)
        self.assertEqual(restored.stationary_since[3][0], 100.)

        for points, speed, ident in ((face + np.r_[.02*rotation[:,0],0.],.24,3),
                                     (face + np.r_[.02*rotation[:,1],0.],.24,3),
                                     (face[::50],.24,3), (face,.4,3), (face,.24,4)):
            moving = observe(101.8, points, settled, speed, ident)
            self.assertNotIn(ident, moving.stationary_interruptions)
            again = observe(101.9, points, moving, ident=ident)
            self.assertEqual(again.stationary_since[ident][0], 101.9)
        # A newly acquired target cannot borrow a cropped face's old age.
        young = observe(101.7, initial)
        young = observe(101.8, face, young, speed=.24)
        self.assertFalse(young.stationary_interruptions)
        # Even with full geometric support, repeated nonzero reports expire.
        late = observe(102., face, flicker, speed=.24)
        late = observe(102.1, face, late)
        self.assertEqual(late.stationary_since[3][0], 102.1)

    def snapshot(self, groups, uncertainty=(0., 0., 0.)):
        h = np.zeros(32); h[8:11] = -2.; h[11] = .2; h[16] = 2.; h[18] = 100.
        h[25:28] = uncertainty
        grid = np.random.RandomState(9).uniform(.3, 1.5, (20, 20, 20))
        return Snapshot(h, grid, groups)

    def test_random_multi_group_shapes_uncertainty_and_forecast_boundaries(self):
        rng = np.random.RandomState(927)
        groups = [(rng.uniform(-.3, .3, 3), cKDTree(rng.uniform(-.8, .8, (23, 3))))
                  for _ in range(2)]
        for shape in ((67, 4), (8, 67, 4), (2, 4, 67, 4)):
            spheres = rng.uniform(-1.5, 1.5, shape); spheres[..., 3] = rng.uniform(.02, .15, shape[:-1])
            times = (np.resize([99.94, 99.95, 100., 100.1, 100.8, 102., 102.001, 100.5], shape[:-2])
                     if shape[:-2] else 100.8)
            for uncertainty in ((0., 0., 0.), (.08, .25, .75), (.02, .01, .02)):
                snapshot = self.snapshot(groups, uncertainty)
                for unknown in (False, True):
                    sample = spheres.copy()
                    if unknown:sample[..., 0, :3] = 2.5
                    for actual, expected in zip(snapshot.query(sample, times), exhaustive(snapshot, sample, times)):
                        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-12)

    def test_distant_spheres_are_skipped_without_losing_minimum_or_soft_cost(self):
        tree = CountingTree([[0., 0., 0.]])
        snapshot = self.snapshot([(np.zeros(3), tree)])
        spheres = np.tile([1., 1., 1., .02], (1, 67, 1))
        spheres[0, 47] = [.07, 0., 0., .02]  # Positive 5cm gap and nonzero soft cost.
        actual = snapshot.query(spheres, 100.)
        expected = exhaustive(snapshot, spheres, 100.)
        for a, b in zip(actual, expected):np.testing.assert_allclose(a, b, atol=1e-15, rtol=0)
        self.assertGreater(tree.queried, 0)
        self.assertLess(tree.queried, 67)
        self.assertGreater(actual[1][0], 0.)

    def test_exact_minimum_ties_and_soft_boundary_remain_included(self):
        snapshot = self.snapshot([(np.zeros(3), cKDTree([[0., 0., 0.]]))])
        snapshot.distance[:] = 10.
        for separation in (.02, .1-1e-12, .1, .1+1e-12, .3):
            spheres = np.tile([1., 1., 1., .02], (1, 67, 1))
            spheres[0, 47:49] = [separation, 0., 0., .02]
            for actual, expected in zip(snapshot.query(spheres, 100.), exhaustive(snapshot, spheres, 100.)):
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


if __name__ == '__main__':
    unittest.main()

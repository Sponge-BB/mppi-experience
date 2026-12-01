import unittest
import numpy as np
from crossing_observer import MovingSurfaces


class TransverseEvidence(unittest.TestCase):
    def setUp(self):
        self.observer = MovingSurfaces()
        self.shape = np.array([[x,y,z] for x in (.0,.25) for y in np.linspace(-.25,.25,7)
                               for z in (.15,.35)])
        self.fixed = np.array([[0.,0.,.15,.32]])

    def frame(self,t,xy,ident=3):
        shape = self.shape + [*xy,0.]
        return self.observer.observe(t,{ident:shape},np.array([1.,0.]),np.zeros(2),self.fixed,0.)

    def test_true_crossing_both_sides(self):
        for sign in (-1,1):
            self.observer = MovingSurfaces()
            results = [self.frame(float(t),[1.2, sign*(-.68+.3*t)]) for t in np.arange(0,1.,.1)]
            self.assertEqual(results[:4],[None]*4)
            self.assertTrue(all(p and .12 < p[2] < 7. for p in results[4:]))

    def test_disappeared_or_stationary_track_never_authorizes_wait(self):
        results=[self.frame(t,[1.,-.6+.3*t]) for t in np.arange(0,1.,.1)]
        self.assertIsNotNone(results[-1])
        self.assertIsNone(self.frame(1.5,[.9,0.],ident=8))
        self.assertTrue(all(self.frame(t,[.9,0.],ident=8) is None for t in np.arange(1.6,3.,.1)))

    def test_passing_or_parallel_tracks(self):
        for t in np.arange(0,1.,.1):
            self.assertIsNone(self.frame(t,[1.4-.3*t,.4]))
        for t in np.arange(2.,3.,.1):
            self.assertIsNone(self.frame(t,[1.2,1.2+.3*t]))

    def test_exits_after_crossing_and_stale_gaps_clear_history(self):
        for t in np.arange(0,1.,.1):
            self.frame(t,[1.2,-.7+.35*t])
        self.assertIsNone(self.frame(1.9,[1.2,-.7+.35*1.9]))
        results=[self.frame(t,[1.2,-.7+.35*t]) for t in np.arange(2.,5.,.1)]
        self.assertTrue(any(p is not None for p in results))
        self.assertIsNone(results[-1])


if __name__=='__main__':
    unittest.main()

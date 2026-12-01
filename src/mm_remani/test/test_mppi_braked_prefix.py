"""Fallback after long detour and retreat fail: preserve near and continued-motion protection."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'/'mppi'))
from active_arm_mppi import Snapshot, WholeBodyMPPI


class BrakedPrefixEvidenceTests(unittest.TestCase):
    def setUp(self):
        header = np.zeros(32)
        header[[4,8,9,10,11,15,16,18,19,26,28]] = [1.,-1.,-1.,-.4,.05,.4,1.5,100.,1.,.25,1.]
        self.snapshot = Snapshot(header,np.full((90,70,32),2.0),
            [(np.array([.6,0.,0.]),cKDTree([[0.,0.,.2]]))],True,(7,))
        self.checked = np.ones((2,7),dtype=bool)
        self.states = np.zeros((2,7,17))
        self.spheres = np.zeros((2,7,1,4))
        self.spheres[:,:,:,1] = 1.
        self.spheres[:,:,:,2:] = [.2,.04]
        self.times = 100. + .5*np.arange(7)
        self.external = np.array([[.35,.30,.25,.23,.1,-.05,-.12],
                                  [.35,.30,.25,.23,.05,-.10,-.20]])
        self.configuration = np.full((2,7),.1)
        self.bounds = np.full((2,7),True)

    def evidence(self):
        return WholeBodyMPPI.braked_prefix_evidence(self.snapshot,100.,.5,self.checked,
            self.states,self.spheres[self.checked],np.broadcast_to(self.times,self.checked.shape)[self.checked],
            self.external,self.configuration,self.bounds,np.ones(2,dtype=bool))

    def test_completed_improving_stop_is_available(self):
        proof=self.evidence()
        self.assertTrue(proof['allowed'][0])
        self.assertAlmostEqual(proof['full_preview_gap_m'][0],-.12)
        self.assertGreater(proof['absolute_gap_m'][0],.02)

    def test_overlap_before_stopping_or_any_worse_far_sample_is_rejected(self):
        for data,index,value in [(self.external,(0,2),-.01), (self.external,(0,5),-.11),
                                 (self.states,(0,3,4),.04), (self.bounds,(0,5),False),
                                 (self.configuration,(0,6),-.01)]:
            with self.subTest(index=index,value=value):
                old=data[index]
                data[index]=value
                self.assertFalse(self.evidence()['allowed'][0])
                data[index]=old

    def test_continued_motion_is_checked_at_its_actual_future_position(self):
        # Center stalls at x=.90 in the held prediction but reaches x=1.50
        # at 2.5 seconds if the person keeps walking. Reject the parked pose.
        self.spheres[0,:,:,0]=1.50
        self.spheres[0,:,:,1]=0.
        self.assertFalse(self.evidence()['allowed'][0])

    def test_new_static_occupancy_vetoes_a_far_improvement(self):
        self.snapshot.distance[:]=.01
        self.assertFalse(self.evidence()['allowed'][0])


class UnconfirmedApproachTests(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        self.planner = WholeBodyMPPI.__new__(WholeBodyMPPI)
        self.planner.limits = dict(vmax=.25,wmax=.35,accel=.25,angular_accel=.8,wheel_v=.25,wheel_a=.298,track=.37)
        self.planner.H,self.planner.dt = 20,.15
        self.planner.model = SimpleNamespace(fixed_spheres=np.array([[.20,.10,.20,.09],[.20,-.10,.20,.09]]))
        self.planner._approach_observation = None
        self.planner._approach_until = -np.inf
        self.state = np.zeros(17)
        self.state[3] = .23
        self.tracking = dict(identity=(3,1),gear=1)
        self.header=np.zeros(32)
        self.header[[4,5,6,7,8,9,10,11,15,16,19,26,28]] = [1,70,55,32,-.8,-1.4,0,.05,.4,1.5,1,.25,1]

    def field(self, stamp, front, z_end=.9):
        h=self.header.copy()
        h[[3,17,18]]=stamp
        axes=[o+(np.arange(n)+.5)*.05 for o,n in zip(h[8:11],h[5:8].astype(int))]
        x,y,z=np.meshgrid(*axes,indexing='ij',sparse=True)
        d=np.sqrt(np.maximum(np.maximum(front-x,x-front-.28),0.)**2
                  +np.maximum(np.maximum(-.62-y,y+.38),0.)**2
                  +np.maximum(np.maximum(.15-z,z-z_end),0.)**2)
        return Snapshot(h,d,[])

    def observe(self, stamp, front, z_end=.9, invalidate=False):
        field=self.field(stamp,front,z_end)
        if invalidate:field.header[4]=0.
        return self.planner.unconfirmed_approach(self.state,field,stamp,self.tracking)

    def test_new_surface_slowdown_is_temporary(self):
        self.assertFalse(self.observe(100.,1.48))
        self.assertTrue(self.observe(100.25,1.30))
        self.assertTrue(self.observe(100.35,1.30))
        self.assertFalse(self.observe(100.70,1.30))

    def test_stationary_wall_and_single_low_scatter_cannot_trigger(self):
        self.assertFalse(self.observe(100.,1.48))
        self.state[0] = .055
        self.assertFalse(self.observe(100.25,1.48))
        self.assertFalse(self.observe(100.55,1.25,z_end=.185))

    def test_invalid_or_restarted_map_discards_history(self):
        self.assertFalse(self.observe(100.,1.48))
        self.assertFalse(self.observe(100.1,1.40,invalidate=True))
        self.assertFalse(self.observe(100.25,1.30))
        self.assertFalse(self.observe(101.,1.10))
        fresh=self.field(101.2,.90)
        fresh.observation_series=object()
        self.assertFalse(self.planner.unconfirmed_approach(self.state,fresh,101.2,self.tracking))

    def test_throttle_changes_the_rollout_command_smoothly(self):
        controls=np.zeros((1,20,8));controls[:,:,0]=.125
        self.planner.last_published_base=(100.,(.23,0.))
        self.planner.shape_detour_controls(controls,self.state,100.15,None)
        self.assertAlmostEqual(controls[0,0,0],.1925)
        self.assertAlmostEqual(controls[0,-1,0],.125)


if __name__ == '__main__':
    unittest.main()

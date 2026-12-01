"""Future-splice protocol behavior with the real adapter; no ROS master.

These tests cover reference continuity and rejection at the transport boundary,
not physical tracking or whole-robot collision safety.
"""
import unittest

import numpy as np

import test_mppi_native_phase as phases
from native_reference_adapter import NativeReferenceAdapter


class FutureHandoffTests(unittest.TestCase):
    def setUp(self):
        self.standby, self.navigation = phases.Kernel(), phases.Kernel()
        self.adapter = NativeReferenceAdapter(self.standby, self.navigation)
        self.adapter.feed_goal(phases.goal(), 10.01)
        self.adapter.feed_trajectory(phases.trajectory(), 10.11)
        self.adapter.feed_progress(phases.progress(20., phase=.2, scale=.5), 20.)

    def plan(self, now):
        return self.adapter.plan(np.zeros(17), np.zeros((1, 4)),
                                 np.zeros(6), None, now)

    def future(self, receipt=20.2):
        # Exactly the endpoint predicted from the frozen old phase/scale at
        # epoch 20.0 for activation 20.7; base and arm share this same epoch.
        endpoint = .2+.5*.7
        self.adapter.feed_trajectory(phases.trajectory(
            start=20.7, x=1.+.2*endpoint, arm_offset=endpoint), receipt)

    def obstruction(self, stamp, identity=10.1):
        msg = phases.NS(header=phases.header(stamp),
                        point=phases.NS(x=1., y=.2, z=identity))
        self.adapter.feed_base_obstruction(msg, stamp)

    def test_delivered_detour_waits_only_in_stale_hint_gap_before_new_start(self):
        self.obstruction(20.)
        self.adapter.detour_reference_start = 10.1
        self.future()
        for now in (20.35, 20.41, 20.55, 20.69, 20.71):
            self.adapter.feed_progress(phases.progress(
                now, phase=0., scale=0., start=20.7), now)
            control, info = self.plan(now)
            if 20.4 < now < 20.7:
                self.assertIsNone(control)
                self.assertEqual(info['reference_status'], 'waiting_detour_handoff')
                self.assertEqual(info['pending_start_stamp'], 20.7)
            else:
                self.assertIsNotNone(control)
                self.assertEqual(info['source_stamp'], 10.1 if now < 20.7 else 20.7)
        self.assertEqual(len(self.navigation.calls), 2)
        self.assertEqual(self.navigation.tracking_calls[0]['base_obstruction'], (1., .2))

    def test_only_matching_clear_releases_the_delivered_detour(self):
        self.obstruction(20.)
        self.adapter.detour_reference_start = 10.1
        self.future()
        self.adapter.feed_progress(phases.progress(20.5, start=20.7), 20.5)
        self.obstruction(20.49, identity=-20.7)
        self.assertEqual(self.plan(20.50)[1]['reference_status'], 'waiting_detour_handoff')
        self.obstruction(20.51)
        self.assertIsNotNone(self.plan(20.52)[0])
        self.assertEqual(self.navigation.tracking_calls[-1]['base_obstruction'], (1., .2))
        self.obstruction(20.50, identity=-10.1)
        self.assertEqual(self.adapter.detour_reference_start, 10.1)
        self.obstruction(20.53, identity=-10.1)
        self.assertIsNone(self.adapter.detour_reference_start)
        self.assertIsNotNone(self.plan(20.54)[0])
        self.assertNotIn('base_obstruction', self.navigation.tracking_calls[-1])

    def test_stale_hint_without_delivered_turn_or_without_replacement_is_not_a_handoff(self):
        self.obstruction(20.)
        self.adapter.feed_progress(phases.progress(20.43), 20.43)
        self.adapter.detour_reference_start = 10.1
        self.assertIsNotNone(self.plan(20.44)[0])
        self.adapter.detour_reference_start = None
        self.future(receipt=20.45)
        self.assertIsNotNone(self.plan(20.46)[0])

    def test_stale_detour_never_overrides_missing_clock_or_cancel(self):
        self.obstruction(20.)
        self.adapter.detour_reference_start = 10.1
        self.future()
        self.assertEqual(self.plan(20.45)[1]['reference_status'], 'native_progress_stale')
        self.assertEqual(self.plan(20.71)[1]['reference_status'], 'waiting_native_progress')
        stop = phases.trajectory()
        stop.action = 2
        self.adapter.feed_trajectory(stop, 20.72)
        self.assertIsNone(self.adapter.detour_reference_start)
        self.assertEqual(self.plan(20.73)[1]['reference_status'], 'native_reference_cancelled')

    def test_old_base_and_arm_continue_until_one_atomic_future_activation(self):
        self.future()
        revision = self.adapter.revision
        for now in (20.21, 20.31, 20.41, 20.51, 20.61):
            self.adapter.feed_progress(phases.progress(
                now, phase=0., scale=0., start=20.7), now)
            result, info = self.plan(now)
            self.assertIsNotNone(result)
            self.assertEqual(self.adapter.revision, revision)
            self.assertEqual(info['source_stamp'], 10.1)
            phase = .2+.5*(now-20.)
            path, arm = self.navigation.calls[-1]
            self.assertAlmostEqual(path[0, 0], 1.+.2*phase)
            self.assertAlmostEqual(arm[0, 0], phase+.5*.1)
        self.adapter.feed_progress(phases.progress(
            20.7, phase=0., scale=1., start=20.7), 20.7)
        result, info = self.plan(20.7)
        self.assertIsNotNone(result)
        self.assertEqual(info['source_stamp'], 20.7)
        self.assertEqual(self.adapter.revision, revision+1)
        path, arm = self.navigation.calls[-1]
        self.assertAlmostEqual(path[0, 0], 1.+.2*.55)
        self.assertAlmostEqual(arm[0, 0], .55+.1)
        self.assertIsNone(self.adapter.pending)

    def test_twenty_ms_delivery_lead_cannot_bypass_existing_thirty_ms_quiet_gate(self):
        self.future(receipt=20.68)
        self.adapter.feed_progress(phases.progress(
            20.7, phase=0., scale=1., start=20.7), 20.7)
        result, info = self.plan(20.7)
        self.assertIsNone(result)
        self.assertEqual(info['reference_status'], 'native_reference_quiet_interval')
        self.assertEqual(self.adapter.native.start, 10.1)
        self.assertIsNotNone(self.adapter.pending)
        result, info = self.plan(20.72)
        self.assertIsNotNone(result)
        self.assertEqual(info['source_stamp'], 20.7)

    def test_appended_future_piece_restarts_quiet_gate_without_mutating_old_arm(self):
        self.future()
        self.adapter.feed_trajectory(phases.trajectory(
            start=20.7, ident=2, x=1.+.2*.55+.4, arm_offset=2.55), 20.69)
        self.assertEqual(self.adapter.native.last_id, 1)
        self.assertEqual(self.adapter.pending['native'].last_id, 2)
        self.adapter.feed_progress(phases.progress(
            20.7, phase=0., scale=1., start=20.7), 20.7)
        result, info = self.plan(20.7)
        self.assertIsNone(result)
        self.assertEqual(info['reference_status'], 'native_reference_quiet_interval')
        self.assertEqual(self.adapter.native.start, 10.1)
        result, info = self.plan(20.73)
        self.assertIsNotNone(result)
        self.assertEqual(self.adapter.native.last_id, 2)
        self.assertEqual(info['source_stamp'], 20.7)

    def test_old_identity_progress_cannot_authorize_future_reference(self):
        self.future()
        self.adapter.feed_progress(phases.progress(
            20.7, phase=.55, scale=.5, start=10.1), 20.7)
        result, info = self.plan(20.7)
        self.assertIsNone(result)
        self.assertEqual(info['reference_status'], 'waiting_native_progress')
        self.assertEqual(self.adapter.native.start, 10.1)

    def test_abort_removes_old_and_future_and_delayed_progress_cannot_revive_them(self):
        self.future()
        stop = phases.trajectory()
        stop.action = 2
        self.assertEqual(self.adapter.feed_trajectory(stop, 20.4), 'cancel')
        self.assertIsNone(self.adapter.pending)
        self.assertFalse(self.adapter.native.refs)
        self.assertEqual(self.adapter.feed_progress(phases.progress(
            20.7, phase=0., scale=1., start=20.7), 20.7),
            'ignored_without_native_reference')
        result, info = self.plan(20.71)
        self.assertIsNone(result)
        self.assertEqual(info['reference_status'], 'native_reference_cancelled')

    def test_abort_accepts_earlier_recovery_without_replaying_cancelled_splices(self):
        self.future()
        self.adapter.feed_trajectory(phases.trajectory(start=20.8), 20.25)
        stop = phases.trajectory()
        stop.action = 2
        self.assertEqual(self.adapter.feed_trajectory(stop, 20.4), 'cancel')
        recovery = phases.trajectory(start=20.5)
        self.assertEqual(self.adapter.feed_trajectory(recovery, 20.52), 'replace')
        for start in (10.1, 20.7, 20.8):
            for ident in (1, 2):
                self.assertEqual(self.adapter.feed_trajectory(
                    phases.trajectory(start=start, ident=ident), 20.55), 'stale_reference')
        self.assertEqual(self.plan(20.56)[1]['reference_status'], 'waiting_native_progress')
        self.assertEqual(self.adapter.feed_progress(
            phases.progress(20.57, start=20.8), 20.57), 'stale_progress')
        self.assertEqual(self.adapter.feed_progress(
            phases.progress(20.58, start=20.5), 20.58), 'accepted')
        control, info = self.plan(20.59)
        self.assertIsNotNone(control)
        self.assertEqual(info['source_stamp'], 20.5)


class ObservedDetourTests(unittest.TestCase):
    """Exercise the delivered-side gate with actual measured 3-D track geometry."""

    def setUp(self):
        self.k = phases.Kernel()
        self.k.model = phases.NS(fixed_spheres=np.array([[0., 0., .20, .24]]))
        self.ad = NativeReferenceAdapter(self.k, self.k, clock=lambda: self.now,
                                         continue_observed_detour=True)
        self.ad.feed_goal(phases.goal(), 10.01)
        self.ad.feed_trajectory(phases.trajectory(), 10.11)
        self.state = np.zeros(17)
        self.state[:2] = [1.03, -.01]
        self.now = 20.
        self.frame(20.)
        self.obstruction(20.)

    def frame(self, stamp, ids=(11,), xy=(1.23, .10), z=.2, map_stamp=None, dynamic_enabled=True):
        self.now = stamp
        self.ad.feed_progress(phases.progress(stamp, phase=.2), stamp)
        meta = np.zeros(32)
        meta[[3, 4, 11, 15, 18, 19, 28]] = [stamp if map_stamp is None else map_stamp, 1., .05, .4, stamp, 1., int(dynamic_enabled)]
        from scipy.spatial import cKDTree
        from active_arm_mppi import Snapshot
        self.snap = Snapshot(meta, None, [(np.zeros(3), cKDTree([[*xy,z]])) for _ in ids], track_ids=ids)
        return self.snap

    def obstruction(self, stamp, sign=1):
        self.ad.feed_base_obstruction(phases.NS(header=phases.header(stamp),
            point=phases.NS(x=1.23, y=.035, z=sign*10.1)), stamp)

    def deliver(self):
        self.ad.mark_detour_delivered(self.now,self.snap,self.state,'right')
        self.assertIsNotNone(self.ad.observed_detour)

    def update(self, stamp, **kwargs):
        self.frame(stamp, **kwargs)
        self.ad.plan(self.state,None,None,self.snap,stamp)
        return self.k.tracking_calls[-1]

    def test_local_route_track_requires_a_fresh_observation_on_the_remaining_gear(self):
        self.obstruction(20., -1)
        local = self.update(20.1)
        self.assertNotIn('base_obstruction', local)
        self.assertEqual(local['local_route_track'], (11, (1.23, .10)))
        for fields in (dict(ids=()), dict(xy=(.8,.02)), dict(xy=(1.25,.6)), dict(z=1.9),
                       dict(dynamic_enabled=False), dict(map_stamp=18.)):
            with self.subTest(fields=fields):
                self.assertNotIn('local_route_track', self.update(20.15, **fields))

    def test_rear_surface_does_not_hide_the_forward_part_of_one_track(self):
        from scipy.spatial import cKDTree
        self.frame(20.)
        # Frozen clock's geometric route still starts behind the measured car.
        # Both sampled positions are nearest to its rear point. The leading
        # point remains inside the measured track and the original swept radius.
        self.state[0]=1.16
        geometry=np.array([[1.04,0.,0.],[1.10,0.,0.]])
        rear=[1.13,.01,.2]
        for front,expected in (([1.19,.08,.2],(11,(1.19,.08))),
                               ([1.19,.45,.2],None),([1.19,.08,1.5],None),
                               ([1.15,.01,.2],None)):
            self.snap.groups=[(np.zeros(3),cKDTree([rear,front]))]
            self.assertEqual(self.ad.route_track_at(20.,self.snap,self.state,geometry),expected)
        # The same geometric rule follows the direction of travel in reverse.
        geometry[:,0]=[1.28,1.22]
        self.snap.groups=[(np.zeros(3),cKDTree([[1.19,.01,.2],[1.13,.08,.2]]))]
        self.assertEqual(self.ad.route_track_at(20.,self.snap,self.state,geometry),(11,(1.13,.08)))

    def test_true_goal_rejoin_requires_current_frozen_final_gear_and_measured_alignment(self):
        self.ad.goal_pose=np.array([1.4,0.,0.])
        self.k.limits={'vmax':.30}
        self.state[:3]=[1.22,0.,0.]
        self.ad.progress=(20.,1.4,0.)
        np.testing.assert_allclose(self.ad.final_gear_goal_at(20.,self.state),[1.4,0.])
        for label,change in (
                ('wrong_target',lambda: setattr(self.ad,'goal_pose',np.array([1.52,0.,0.]))),
                ('wrong_heading',lambda: self.state.__setitem__(2,1.2)),
                ('already_there',lambda: self.state.__setitem__(0,1.4)),
                ('no_progress',lambda: self.state.__setitem__(0,1.)),
                ('stale_progress',lambda: setattr(self.ad,'progress',(19.,1.4,0.))),
                ('moving_phase',lambda: setattr(self.ad,'progress',(20.,1.4,1.))),
                ('expired',lambda: setattr(self.ad,'progress',(20.,2.,0.))),
                ('pending',lambda: setattr(self.ad,'pending',{})),
                ('cancelled',lambda: setattr(self.ad,'active',False)),
                ('drive_stop',lambda: setattr(self.ad,'base_speed_limit',0.))):
            with self.subTest(label=label):
                self.ad.goal_pose=np.array([1.4,0.,0.]);self.ad.active=True
                self.ad.pending=None;self.ad.base_speed_limit=None
                self.ad.progress=(20.,1.4,0.);self.state[:3]=[1.22,0.,0.]
                change()
                self.assertIsNone(self.ad.final_gear_goal_at(20.,self.state))

    def test_cautious_gap_comparison_requires_one_stationary_and_unchanged_track(self):
        snap = self.frame(20.,ids=(11,))
        velocity,tree = snap.groups[0]
        snap.stationary_since[11]=(19.95,tree)
        self.assertFalse(snap.confirmed_single_stationary_track(11))
        snap.stationary_since[11]=(19.,tree)
        self.assertTrue(snap.confirmed_single_stationary_track(11))
        self.assertFalse(snap.confirmed_single_stationary_track(12))
        velocity[1]=.12
        self.assertFalse(snap.confirmed_single_stationary_track(11))
        velocity[1]=0.
        snap.track_ids=(11,12)
        self.assertFalse(snap.confirmed_single_stationary_track(11))
        snap.track_ids=(11,)
        snap.header[28]=0.
        self.assertFalse(snap.confirmed_single_stationary_track(11))

    def test_frozen_clock_supplies_independent_geometric_preview_in_same_gear(self):
        self.frame(20.1)
        self.now = 20.11
        self.ad.feed_progress(phases.progress(self.now, phase=.2, scale=0.), self.now)
        self.ad.plan(self.state,None,None,self.snap,self.now)
        tracking = self.k.tracking_calls[-1]
        self.assertAlmostEqual(np.ptp(tracking['base_samples'][:,0]), 0.)
        self.assertGreater(np.ptp(tracking['detour_geometry'][:,0]), self.ad.resume_distance)
        self.assertTrue(np.all(tracking['detour_geometry'][:,3] > 0.))

    def test_distinct_fresh_scans_and_actual_dispatch_are_required(self):
        self.assertIn('base_obstruction', self.update(20.2))
        self.assertNotIn('base_obstruction', self.update(20.41))
        self.setUp()
        self.deliver()
        self.update(20.2)
        tracking=self.update(20.51)
        self.assertEqual(tracking['observed_detour_side'], -1.)
        self.assertEqual(tracking['base_obstruction'], (1.23,.1))
        self.assertIsNone(self.ad.obstruction_at(20.51))
        self.assertIsNone(self.ad.detour_hit(20.92,self.snap,self.state))
        self.assertNotIn('base_obstruction', self.update(20.93))

    def test_clear_replacement_track_ambiguity_and_departure_release(self):
        for reason, fields in [('track_changed',dict(ids=(12,))), ('empty',dict(ids=())),
                               ('ambiguous',dict(ids=(11,12))), ('above_base',dict(z=1.9)),
                               ('other_side',dict(xy=(1.23,-.09))),
                               ('off_route',dict(xy=(1.23,.44))),
                               ('stale_map',dict(map_stamp=20.)), ('disabled_with_cached_points',dict(dynamic_enabled=False)),
                               ('late_scan',{})]:
            with self.subTest(reason=reason):
                self.setUp()
                self.deliver()
                self.update(20.2)
                self.assertNotIn('base_obstruction', self.update(20.65 if reason=='late_scan' else 20.51, **fields))
                self.assertIsNone(self.ad.observed_detour)
                self.assertNotIn('base_obstruction', self.update(20.71))
        self.setUp()
        self.deliver()
        self.update(20.2)
        self.obstruction(20.40,-1)
        self.assertNotIn('base_obstruction', self.update(20.44))
        self.assertIsNone(self.ad.detour_reference_start)

    def test_single_source_cannot_rearm_on_different_track_and_changed_reference(self):
        self.deliver()
        self.update(20.15,ids=(12,))
        self.ad.mark_detour_delivered(20.15,self.snap,self.state,'left')
        self.assertIsNone(self.ad.observed_detour)
        self.assertNotIn('base_obstruction', self.update(20.41,ids=(12,)))
        self.setUp()
        self.deliver()
        self.ad.feed_trajectory(phases.trajectory(start=20.4),20.35)
        self.assertIsNone(self.ad.observed_detour)
        self.ad.feed_progress(phases.progress(20.41,start=20.4),20.41)
        self.assertEqual(self.ad.native.start,20.4)
        self.assertIsNone(self.ad.detour_reference_start)
        self.assertIsNone(self.ad.detour_hit(20.42,self.snap,self.state))

    def test_side_is_retained_while_feasible_and_can_switch_if_only_other_side_is_free(self):
        from active_arm_mppi import WholeBodyMPPI
        k = self.k
        k.limits = {'wmax': .5}
        k._obstruction_side = None
        k.record_visual_rollouts = lambda *args, **kwargs: None
        k.advance = lambda z, u: z
        k.proposals = lambda *args, **kwargs: (np.zeros((1,k.H,8)), [])
        z = np.zeros((6,k.H+1,17))
        z[:,-1,:3] = [[.3,0.,0.],[.2,.2,.4],[.2,-.2,-.4],
                        [.2,.2,.4],[.2,-.2,-.4],[0.,0.,0.]]
        path = np.array([[0.,0.,0.,.15],[1.,0.,0.,.15]])
        tracking = dict(base_samples=path, gear=1, base_obstruction=(1.,0.),
                        resume_distance=.05, identity=(10.,), observed_detour_side=-1.)
        state = np.zeros(17)
        for valid, expected in [(np.ones(6,dtype=bool),'right'),
                                (np.array([1,1,0,1,0,1],dtype=bool),'left'),
                                (np.array([1,0,0,0,0,1],dtype=bool),'yield')]:
            k.evaluate = lambda *args, **kwargs: (np.arange(6),valid,np.ones(6),z)
            _, info = WholeBodyMPPI.obstruction_arcs(k,state,path,np.zeros(6),self.snap,20.,tracking)
            self.assertEqual(info['selected_family'], expected)

    def test_initial_clearance_ranking_requires_one_current_observed_blocker(self):
        self.assertEqual(self.update(20.10)['clearance_track_id'],11)
        self.assertNotIn('clearance_track_id',self.update(20.2,ids=(11,12)))
        self.assertNotIn('clearance_track_id',self.update(20.25,xy=(1.23,.45)))
        self.ad.continue_observed_detour=False
        self.assertNotIn('clearance_track_id',self.update(20.30))
        self.ad.continue_observed_detour=True
        self.assertNotIn('clearance_track_id',self.update(20.45))

    def test_new_slow_hint_rechecks_delivered_side_against_current_body(self):
        self.deliver()
        self.obstruction(20.15)
        self.assertEqual(self.update(20.2)['observed_detour_side'],-1.)
        self.ad.mark_detour_delivered(20.2,self.snap,self.state,'right')
        self.assertNotIn('clearance_track_id',self.update(20.21,ids=(12,)))
        self.obstruction(20.23)
        changed=self.update(20.25,ids=(12,))
        self.assertNotIn('observed_detour_side',changed)
        self.assertEqual(changed['clearance_track_id'],12)

    def test_initial_clearance_compares_valid_equal_speed_peers_with_grid_tolerance(self):
        from active_arm_mppi import WholeBodyMPPI
        k = self.k
        k.limits = {'wmax': .5}
        k.record_visual_rollouts = lambda *args, **kwargs: None
        k.advance = lambda z, u: z
        k.proposals = lambda *args, **kwargs: (np.zeros((1,k.H,8)), [])
        z = np.zeros((6,k.H+1,17))
        z[:,-1,:3] = [[.3,0.,0.],[.2,.2,.4],[.2,-.2,-.4],
                        [.2,.2,.4],[.2,-.2,-.4],[0.,0.,0.]]
        path = np.array([[0.,0.,0.,.15],[1.,0.,0.,.15]])
        state = np.zeros(17)
        tracking = dict(base_samples=path, gear=1, base_obstruction=(1.,0.),
                        resume_distance=.05, identity=(10.,), clearance_track_id=11)
        cost = np.array([0.,2.,1.,8.,9.,10.])
        # Original cost favours normal right. The slow options have much more
        # clearance but do not displace normal speed under this preference.
        for left,right,allowed,side in [(.14,.07,True,'left'),(.11,.08,True,'right'),
                                        (.48,.25,True,'right'),(.30,.01,False,'right')]:
            k._obstruction_side = None
            k.last_external_gaps=np.array([.1,left,right,.9,.8,.2])
            valid=np.ones(6,dtype=bool)
            valid[1]=allowed
            k.evaluate=lambda *a,**kw:(cost,valid,np.ones(6),z)
            _,info=WholeBodyMPPI.obstruction_arcs(k,state,path,np.zeros(6),self.snap,20.,tracking)
            self.assertEqual(info['selected_family'],side)
            self.assertEqual(info['base_obstruction_search']['selected_clearance_m'],
                             left if side=='left' else right)
        tracking.pop('clearance_track_id')
        k._obstruction_side=None
        k.last_external_gaps=np.array([.1,.3,.01,.9,.8,.2])
        k.evaluate=lambda *a,**kw:(cost,np.ones(6,dtype=bool),np.ones(6),z)
        _,info=WholeBodyMPPI.obstruction_arcs(k,state,path,np.zeros(6),self.snap,20.,tracking)
        self.assertEqual(info['selected_family'],'right')
        self.assertNotIn('clearance_track_id',info['base_obstruction_search'])

    def test_ranked_initial_arc_rechecks_person_identity_at_publication(self):
        from unittest.mock import Mock, patch
        from types import SimpleNamespace
        from test_mppi_reference_wait import ReferenceWaitDeliveryTests, gates
        from test_mppi_collision import MoveJIntentTests
        from whole_body_mppi import checked_first_step
        for latest_id,comparison,stable,latest_gap in (
                (11,None,True,.20),(12,None,True,.20),(None,None,True,.20),
                (11,'improving',False,.20),(11,'improving',True,.13),
                (11,'passing_bottleneck',True,.16),(11,'passing_bottleneck',True,.13),
                (11,'parallel_corridor',True,.16),(11,'parallel_corridor',True,.13),
                (11,'final_gear_rejoin',True,.16),(11,'final_gear_rejoin',True,.13),
                (11,'final_gear_gone',True,.16),(11,'final_gear_moved',True,.16),
                (11,'final_gear_rejoin',False,.16)):
            with self.subTest(latest_id=latest_id,comparison=comparison,stable=stable,latest_gap=latest_gap):
                entry=ReferenceWaitDeliveryTests()
                entry.setUp()
                entry.feed(gates.message(100.))
                node=entry.node
                node.safety_speed_limit=.05
                node.continue_observed_detour=True
                node.reference.detour_reference_start=None
                node.reference.native=SimpleNamespace(start=98.)
                node.reference.obstruction_at=Mock(return_value=(1.,.2))
                node.reference.detour_hit=Mock(return_value=(1.,.2))
                node.reference.clearance_track_at=Mock(return_value=latest_id)
                node.reference.mark_detour_delivered=Mock()
                node.snapshot.header=np.full(32,.05)
                node.snapshot.confirmed_single_stationary_track=Mock(return_value=stable)
                node.reference.status.return_value=dict(reference_status='native_reference_ready',
                                                        native_gear_block=0)
                node.reference.plan.side_effect=None
                controls=np.array([[.02,-.1,0.,0.,0.,0.,0.,0.]])
                search = dict(hit_xy=(1.,.2),clearance_track_id=11)
                goal_profile = comparison is not None and comparison.startswith('final_gear_')
                if goal_profile:
                    search.update(profile='final_gear_rejoin',track_id=11,goal_xy=[2.,0.])
                    target = None if comparison=='final_gear_gone' else (
                        [2.01,0.] if comparison=='final_gear_moved' else [2.,0.])
                    node.reference.final_gear_goal_at=Mock(return_value=target)
                elif comparison:
                    search.update(profile='cautious_alongside',track_id=11,pass_gap_comparison=comparison)
                # Run the real publication/lease and brake check. Only the
                # latest distance field and test robot geometry are synthetic.
                fixture=MoveJIntentTests()
                fixture.setUp()
                fixture.model.fixed_spheres=np.zeros((1,4))
                node.kernel=fixture.kernel
                node.reference.navigation=fixture.kernel
                node.snapshot.query=lambda spheres,times:(np.full(len(times),latest_gap),np.zeros(len(times)))

                node.reference.plan.return_value=((controls,entry.predicted),dict(
                    selection='obstruction_arc',selected_family='right',source_stamp=98.,
                    native_gear_block=0,base_obstruction_search=search))
                with patch('whole_body_mppi.rospy.get_time',return_value=entry.now), \
                        patch('whole_body_mppi.checked_first_step',wraps=checked_first_step) as checked:
                    node.cycle()
                minimum = .15 if goal_profile or comparison in ('parallel_corridor','passing_bottleneck') else (.1 if comparison else 0.)
                same_goal = comparison not in ('final_gear_gone','final_gear_moved')
                if latest_id==11 and stable and latest_gap >= minimum and same_goal:
                    node.arm_pub.publish.assert_called_once()
                    node.reference.mark_detour_delivered.assert_called_once()
                    if comparison:
                        self.assertAlmostEqual(checked.call_args.kwargs['minimum_external_gap'],minimum)
                else:
                    node.arm_pub.publish.assert_not_called()
                    node.reference.mark_detour_delivered.assert_not_called()
                    expected = ('command_hold_or_braking_rejected_by_latest_state_or_map'
                                if latest_gap < minimum else 'reference_changed_before_delivery')
                    self.assertEqual(node._last_rejection_reason,expected)

    def test_ahead_and_on_current_route_are_independent_of_seed_box(self):
        self.deliver()
        self.update(20.2)
        self.state[0]=1.24
        self.assertNotIn('base_obstruction',self.update(20.5))
        self.setUp()
        self.k.model.fixed_spheres[:,3]=.005
        self.ad.mark_detour_delivered(20.,self.snap,self.state,'left')
        self.assertIsNone(self.ad.observed_detour)


if __name__ == '__main__':
    unittest.main(verbosity=2)

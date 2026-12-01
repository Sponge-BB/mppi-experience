"""Offline frozen-reference regressions; these are not hardware validation."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'/'mppi'))
from active_arm_mppi import WholeBodyMPPI, wrap
from native_reference_adapter import NativeReferenceAdapter
import test_mppi_native_phase as phases


class SmallRobot:
    def body_spheres_batch(self, q, base):
        spheres = np.zeros((len(q), 1, 4))
        spheres[:, 0, :2] = base[:, :2]
        spheres[:, 0, 3] = .01
        return spheres

    def configuration_gaps_batch(self, q):
        return np.ones(len(q))


class Scene:
    def __init__(self, gap=1.):
        self.gap = gap

    def query(self, spheres, times):
        return np.full(len(times), self.gap), np.zeros(len(times))


def kernel(horizon=12):
    planner = WholeBodyMPPI(SmallRobot(),
        dict(track=.37, vmax=.05, wmax=.35, wheel_v=.2296,
             accel=.1, angular_accel=.3, wheel_a=.2975),
        (np.full(6, -3.), np.full(6, 3.), np.full(6, .15), np.full(6, .35)),
        [], enabled=False, horizon=horizon, random_samples=0)
    planner._legacy_native = None
    return planner


def frozen(pose=(0., 0., 1.)):
    return np.tile(np.r_[pose, 0.], (2, 1))


def tracking(reference, horizon=12, gear=1, key=('goal', 'native'), resume=.05):
    # A frozen virtual clock still has a geometrically defined native tangent.
    samples = np.tile(np.r_[reference[0], 0., .2], (horizon+1, 1))
    return dict(gear=gear, identity=key, resume_distance=resume,
                base_samples=samples, yaw_hold_speed=.04)


class FrozenGuidanceTests(unittest.TestCase):
    def test_only_a_delivered_safe_same_track_curve_can_be_retained(self):
        from types import SimpleNamespace
        planner, measured = kernel(), np.zeros(17)
        ctx = dict(identity=('goal', 'route'))
        planner._tracking_key = ctx['identity']
        snap = SimpleNamespace(header=np.zeros(32))
        snap.header[[11,15]] = [.05,.4]
        search = dict(track_id=7, side_sign=1., arc_template=1, side_normal=[0.,1.],
                      cell_m=.05, scan_timeout_s=.4)
        controls = np.zeros((8,planner.H,8))
        controls[1,:,0] = .08
        states = np.zeros((8,planner.H+1,17))
        states[[1,5],-1,:2] = [[.18,.08],[.11,.09]]
        planner.last_external_gaps = np.array([0.,.17,0.,0.,0.,.02,0.,0.])
        def choose(now, safe=(1,5), track=7):
            return planner.keep_progressing_arc(5,np.array(safe),controls,states,
                np.zeros(8),np.array([1.,0.]),np.array([0.,1.]),1.,measured,snap,track,ctx,now)
        self.assertEqual(choose(10.),5)
        planner.note_delivered_arc(search,measured,10.)
        self.assertEqual(choose(10.2),1)
        self.assertEqual(choose(10.2,safe=(5,)),5)
        self.assertEqual(choose(10.5),5)
        self.assertEqual(choose(10.2,track=8),5)
        ctx['identity'] = ('new goal','new route')
        self.assertEqual(choose(10.2),5)
        ctx['identity'] = planner._tracking_key
        planner.last_external_gaps[5] = .28
        self.assertEqual(choose(10.2),5)
        # A rotation-only choice may give way to a full-body checked translating
        # choice after repeated issued turns at the same observed position.
        search['arc_template'] = 5
        for t in (11.,11.3,11.6):
            planner.note_delivered_arc(search,measured,t)
        self.assertEqual(choose(11.7),1)  # A roomy normal arc advances a full extra cell.
        planner.last_external_gaps[1] = .09
        self.assertEqual(choose(11.7),5)  # No early upshift below two cells.
        self.assertEqual(choose(11.85),1)
        measured[1] = .05
        self.assertEqual(choose(11.85),5)
        self.assertEqual(choose(11.85,safe=(5,)),5)

    def test_finite_arc_keeps_future_occupancy_and_the_full_stop_check(self):
        class Wall(Scene):
            def __init__(self):
                self.header = np.zeros(32)
                self.header[[11,16,18]] = [.01,1.5,10.]
                self.future_blocked = False
            def query(self, spheres, times):
                distance = .062-spheres[:,0,0]
                if self.future_blocked:
                    distance = np.where(times>11.6,-.01,distance)
                return distance,np.zeros(len(times))
        planner, state = kernel(horizon=20), np.zeros(17)
        planner.limits.update(vmax=.18,accel=.25)
        ref = frozen((0.,0.,0.))
        ctx, scene = tracking(ref,horizon=20), Wall()
        controls = np.zeros((4,20,8))
        controls[1:3,:,0] = .08
        controls[1,:,1],controls[2,:,1] = .3,-.3
        def step():
            _,valid,_,_ = planner.evaluate(state,controls,ref,state[5:11],scene,10.,ctx)
            self.assertFalse(valid[1:3].any())
            response = planner.short_obstruction_arc(state,ref,state[5:11],scene,10.,
                ctx,controls,np.array([1.,-1.]),np.array([1.,0.]),np.array([0.,1.]),1.)
            self.assertEqual(len(planner.last_external_gaps),len(controls))
            return response
        (motion,path),report = step()
        self.assertEqual(report['first_step_template'],1)
        self.assertTrue(all(report['short_valid']))
        self.assertGreater(path[-1,0],.02)
        self.assertGreater(path[-1,1],0.)
        np.testing.assert_array_equal(motion[round(report['short_move_s']/planner.dt):],0.)
        self.assertLess(np.max(np.abs(path[-1,3:5])),.003)
        scene.future_blocked=True
        self.assertIsNone(step())

    def test_frozen_local_obstacle_uses_checked_side_arcs_and_obeys_a_zero_limit(self):
        planner, state = kernel(horizon=20), np.zeros(17)
        planner.model.fixed_spheres = np.array([[0., 0., 0., .15]])
        reference = frozen((0., 0., 0.))
        context = tracking(reference, horizon=20)
        geometry = context['base_samples'].copy()
        geometry[:, 0] = .2*planner.dt*np.arange(len(geometry))
        geometry[:, 3] = .2
        context.update(detour_geometry=geometry, local_route_track=(9, (.5, 0.)),
                       base_speed_limit=.04)
        scene = Scene()
        scene.header = np.full(32, .05)
        result, info = planner.plan(state, reference, state[5:11], scene, 100., tracking=context)
        self.assertEqual(info.get('selection'), 'obstruction_arc')
        self.assertEqual(info['base_obstruction_search']['local_track_id'], 9)
        self.assertGreater(result[0][0, 0], 0.)
        self.assertLessEqual(np.max(result[0][:,0]), .04)
        self.assertGreater(abs(result[0][0,1]), .01)
        self.assertTrue(planner.lease_brake(state, result[0], scene, 100.)[0])
        context['base_speed_limit'] = 0.
        result, info = planner.plan(state, reference, state[5:11], scene, 100., tracking=context)
        self.assertNotEqual(info.get('selection'), 'obstruction_arc')
        np.testing.assert_array_equal(result[0][0,:2], 0.)
        context['base_speed_limit'] = .04
        scene.gap = -1.
        result, _ = planner.plan(state, reference, state[5:11], scene, 100., tracking=context)
        self.assertIsNone(result)

    def test_forecasted_person_adds_two_checked_wide_turns_to_the_original_arcs(self):
        from scipy.spatial import cKDTree
        from active_arm_mppi import Snapshot
        planner, state = kernel(horizon=20), np.zeros(17)
        planner.model.fixed_spheres = np.array([[0., 0., 0., .01]])
        reference = frozen((0., 0., 0.))
        context = tracking(reference, horizon=20)
        geometry = context['base_samples'].copy()
        geometry[:,0] = .2*planner.dt*np.arange(len(geometry))
        geometry[:,3] = .2
        context.update(detour_geometry=geometry, base_obstruction=(.40,.0),
                       base_speed_limit=.05, clearance_track_id=7)
        h = np.zeros(32)
        h[[3,4,8,9,10,11,15,16,18,19,26,28]] = [
            100.,1.,-1.,-1.,-.4,.05,.4,1.5,100.,1.,.1,1.]
        tree = cKDTree([[.4,0.,0.],[.4,.1,.12]])
        scene = Snapshot(h,np.ones((60,60,30)),[(np.zeros(3),tree)],True,(7,))
        _, info = planner.plan(state,reference,state[5:11],scene,100.,tracking=context)
        search = info['base_obstruction_search']
        self.assertEqual(search['track_id'],7)
        self.assertEqual(len(search['valid']),8)
        self.assertTrue(any(search['valid'][5:7]))
        # After the measured body has lateral clearance, aim parallel to the
        # route. Compare these candidates on the same map, including braking.
        initial_side = info['selected_family']
        state[1] = .44 if initial_side == 'left' else -.32
        _, info = planner.plan(state,reference,state[5:11],scene,100.,tracking=context)
        passed = info['base_obstruction_search']
        self.assertEqual(len(passed['valid']),10)
        self.assertEqual(passed['profile'],'alongside')
        self.assertEqual(info['selected_family'],initial_side)
        self.assertTrue(passed['valid'][7])
        # Occupancy on the chosen side defeats both passing proposals. A wall
        # on the opposite side leaves the checked, parallel path usable.
        sign = 1 if initial_side == 'left' else -1
        xx, yy = np.meshgrid(h[8]+(np.arange(60)+.5)*h[11],
                             h[9]+(np.arange(60)+.5)*h[11],indexing='ij')
        for wall_side in (-sign,sign):
            distance = np.hypot(np.maximum(.12-xx,0.),np.maximum(.16-wall_side*yy,0.))
            scene.distance = np.repeat(distance[:,:,None],30,axis=2)
            _, info = planner.plan(state,reference,state[5:11],scene,100.,tracking=context)
            search = info['base_obstruction_search']
            if wall_side == sign:
                self.assertFalse(any(search['valid'][7:9]))
                self.assertNotEqual(search.get('profile'),'alongside')
            else:
                self.assertTrue(search['valid'][7])
                self.assertEqual(search['profile'],'alongside')
        scene.distance.fill(1.)
        # Only the braking tail is obstructed. Both profiles reach the end
        # of their three-second motion without crossing this moving obstacle.
        from unittest.mock import patch
        original_query = scene.query
        def tail_collision(spheres, times):
            gap, penalty = original_query(spheres,times)
            tail = (times > 100.+planner.H*planner.dt+1e-8) & (spheres[:,0,0] > .07)
            return np.where(tail,-.02,gap),penalty
        with patch.object(scene,'query',side_effect=tail_collision):
            _, info = planner.plan(state,reference,state[5:11],scene,100.,tracking=context)
            search = info['base_obstruction_search']
            self.assertFalse(any(search['valid'][7:9]))
            self.assertNotEqual(search.get('profile'),'alongside')
        # Reaching the obstacle centerline withdraws the passing profile
        # even if the last choice for this track was a valid parallel move.
        state[1] = .02
        _, info = planner.plan(state,reference,state[5:11],scene,100.,tracking=context)
        self.assertEqual(len(info['base_obstruction_search']['valid']),8)
        h[28] = 0. # Even if a caller retains the last cloud, it is no longer a trusted track.
        _, info = planner.plan(state,reference,state[5:11],scene,100.,tracking=context)
        self.assertEqual(len(info['base_obstruction_search']['valid']),6)

    def test_parallel_bottleneck_checks_dip_exit_and_immediate_brake_room(self):
        from unittest.mock import patch
        from scipy.spatial import cKDTree
        from active_arm_mppi import Snapshot
        planner, state = kernel(horizon=20), np.zeros(17)
        state[1] = .45
        planner.limits['vmax'] = .2
        planner.model.fixed_spheres = np.array([[0.,0.,0.,.01]])
        reference = frozen((0.,0.,0.))
        context = tracking(reference,horizon=20)
        geometry = context['base_samples'].copy()
        geometry[:,0] = .2*planner.dt*np.arange(len(geometry))
        geometry[:,3] = .2
        context.update(detour_geometry=geometry,base_obstruction=(.4,0.),
                       base_speed_limit=.18,local_track_id=7,observed_detour_side=1.)
        h = np.zeros(32)
        h[[3,4,8,9,10,11,15,16,18,19,28]] = [
            100.,1.,-1.,-1.,-.4,.05,.4,1.5,100.,1.,1.]
        tree = cKDTree([[.4,0.,0.],[.4,.1,.12]])
        scene = Snapshot(h,np.ones((60,60,30)),[(np.zeros(3),tree)],True,(7,),
                         stationary_since={7:(98.,(tree.mins[:2],tree.maxes[:2]))})
        for future,terminal,progress,static,immediate,accept in (
                (.026,.033,.18,.30,.17,True), ((.020,.026),.033,.18,.30,.17,True),
                ((.020,.026),.033,.18,.30,.14,False), (.024,.033,.18,.30,.17,False),
                (.026,.028,.18,.30,.17,False), (.026,.033,.08,.30,.17,False),
                (.026,.033,.18,.14,.17,False), (.026,.033,.18,.30,.14,False)):
            with self.subTest(future=future,terminal=terminal,progress=progress,
                              static=static,immediate=immediate):
                slow_checks = []
                planner.capture_rollouts = True
                planner.visual_rollouts = None
                def evaluate(start,controls,ref,arm,field,now,tracking=None):
                    count = len(controls)
                    predicted = np.tile(start,(count,planner.H+1,1))
                    valid = np.zeros(count,dtype=bool)
                    valid[-1] = True
                    if count == 10:  # Existing candidates yield; parking is checked.
                        gaps = np.r_[np.full(9,-.01),.029]
                        ends = gaps
                    else:
                        if field.groups:
                            # The sharper outward arc can sweep the rear toward
                            # the person. The gentler arc still faces every gate.
                            seq = future if isinstance(future,tuple) else (future,future)
                            gaps = np.array([seq[len(slow_checks)]])
                            slow_checks.append(controls.copy())
                        else:
                            gaps = np.array([static])
                        ends = np.array([terminal])
                        predicted[0,-1,:2] += [progress,.05]
                    planner.last_external_gaps = gaps
                    planner.last_external_stop_gaps = ends
                    planner.last_evaluation_diagnostics = {}
                    return np.ones(count),valid,gaps,predicted
                def query(spheres,times):
                    return np.full(len(times),immediate),np.zeros(len(times))
                planner._obstruction_side = None
                with patch.object(planner,'evaluate',side_effect=evaluate), patch.object(Snapshot,'query',side_effect=query):
                    _,info=planner.obstruction_arcs(state,reference,state[5:11],scene,100.,context)
                # The ten base candidates are followed by the actual single-arc
                # trials. A static-only recheck is not an extra candidate.
                checked = planner.visual_rollouts[1][10:]
                expected = np.zeros(len(slow_checks),dtype=bool)
                if accept:
                    expected[-1] = True
                np.testing.assert_array_equal(checked, expected)
                if accept:
                    search = info['base_obstruction_search']
                    self.assertEqual(search['pass_gap_comparison'],'passing_bottleneck')
                    self.assertEqual(search['cautious_yaw_bias_rad'],.25 if isinstance(future,tuple) else .35)
                    self.assertEqual(len(slow_checks),2 if isinstance(future,tuple) else 1)
                    if len(slow_checks)==2:
                        self.assertFalse(np.array_equal(slow_checks[0],slow_checks[1]))
                else:
                    self.assertEqual(info['selection'],'obstruction_yield')

    def test_true_goal_hint_cannot_authorize_crossing_the_person_or_turning_in_front(self):
        from unittest.mock import patch
        p=kernel();x=np.zeros(17)
        context=dict(final_gear_goal=np.array([.4,0.]))
        body=p.spheres(x[None])[0];field=Scene();field.header=np.zeros(32);field.header[11]=.05
        for points in (np.array([[.12,0.],[.16,.1]]),np.array([[.30,-.35],[.32,-.40]])):
            with patch.object(p,'evaluate',side_effect=AssertionError('invalid corridor accepted')):
                result=p.final_gear_rejoin(x,None,None,field,100.,context,None,body,points,7,1.,.10,.10)
            self.assertIsNone(result)

    def test_parallel_pass_measures_the_full_swept_side_and_braking_tail(self):
        from unittest.mock import patch
        from scipy.spatial import cKDTree
        from active_arm_mppi import Snapshot
        p=kernel(horizon=25);p.limits['vmax']=.2
        p.model.fixed_spheres=np.array([[0.,0.,0.,.01]])
        x=np.zeros(17);x[1]=.4
        ref=frozen((0.,.4,0.));ctx=tracking(ref,horizon=p.H)
        h=np.zeros(32);h[11]=.05
        points=np.array([[0.,0.],[.04,.02]])
        tree=cKDTree(np.c_[points,np.zeros(2)])
        field=Snapshot(h,np.ones((8,8,8)),[(np.zeros(3),tree)],True,(7,))
        initial=p.spheres(x[None])[0]
        for scenario in ('parallel','only_outward','only_parallel','toward_person','blocked_across','not_abreast','park_gap',
                         'brake_tail','static_tight','strict_hold'):
            with self.subTest(scenario=scenario):
                p.capture_rollouts = True
                p.visual_rollouts = None
                forward=np.zeros((p.H,8));forward[:,0]=.14
                alternate=forward.copy()
                if scenario in ('only_outward','toward_person'):forward[:,1]=-.35
                if scenario in ('only_parallel','toward_person'):alternate[:,1]=-.35
                candidates=np.stack((forward,alternate))
                matched=points.copy()
                if scenario=='blocked_across': matched[1,1]=.6
                if scenario=='not_abreast': matched[:,0]+=.5
                def query(snap,spheres,times):
                    gap=np.full(len(times),.28)
                    if snap.groups and snap.hold_obstacle_endpoint_in_preview:
                        gap[:]=.12
                        if scenario=='park_gap':
                            gap[spheres[:,0,0]>.04]=.11
                        if scenario=='brake_tail':
                            gap[(times>100.+p.H*p.dt) & (spheres[:,0,0]>.04)]=-.01
                    if not snap.groups and scenario=='static_tight':gap[:]=.14
                    if not snap.hold_obstacle_endpoint_in_preview and scenario=='strict_hold':gap[:]=.14
                    return gap,np.zeros_like(gap)
                with patch.object(Snapshot,'query',new=query):
                    result=p.parallel_pass(x,ref,x[5:11],field,100.,ctx,candidates,np.zeros_like(forward),
                                           initial,matched,np.array([1.,0.]),np.array([0.,1.]),1.,7)
                if scenario in ('blocked_across','not_abreast'):
                    self.assertIsNone(p.visual_rollouts)
                elif result is None:
                    np.testing.assert_array_equal(p.visual_rollouts[1],np.zeros(4,dtype=bool))
                else:
                    paths, flags = p.visual_rollouts
                    self.assertEqual(int(flags.sum()),1)
                    self.assertLessEqual(len(flags),4)
                    np.testing.assert_array_equal(paths[flags][0],result[1][:,:3])
                if scenario in ('parallel','only_outward','only_parallel'):
                    self.assertEqual(result[3]['pass_gap_comparison'],'parallel_corridor')
                    self.assertEqual(result[3]['side_profile'],'outward' if scenario=='only_outward' else 'parallel')
                    self.assertGreater(result[3]['advance_m'],.05)
                    self.assertAlmostEqual(result[3]['side_gap_m'],result[3]['parked_side_gap_m'])
                else:
                    self.assertIsNone(result)

    def test_terminal_pass_exports_only_decided_moving_candidates(self):
        from unittest.mock import patch
        from scipy.spatial import cKDTree
        from active_arm_mppi import Snapshot
        p = kernel(horizon=5)
        p.capture_rollouts = True
        x = np.zeros(17); x[1] = .4
        body = np.array([[0.,.4,.15,.05]])
        points = np.array([[0.,.0],[.02,.01]])
        h = np.zeros(32);h[11] = .05
        scene = Snapshot(h,np.ones((8,8,8)),[(np.zeros(3),cKDTree(np.c_[points,np.zeros(2)]))],
                         True,(7,))
        ctx = dict(final_gear_goal=np.array([1.,.4]), gear=1., resume_distance=.04,
                   detour_geometry=np.tile([0.,.4,0.,.2],(p.H+1,1)))
        controls = np.zeros((1,p.H,8))
        for static,lease,flags in (([.14,.14],.2,[False,False]),([.2,.2],.14,[False,False]),
                                  ([.14,.2],.2,[False,True]),([.2,.2],.2,[True])):
            p.visual_rollouts = None
            def evaluate(start,controls,ref,arm,field,now,tracking):
                k = len(controls)
                states = np.tile(start,(k,p.H+1,1));states[:,-1,0] = [.2,.3][:k]
                p.last_external_gaps = np.ones(k)*.2 if field.groups else np.array(static[:k])
                p.last_external_stop_gaps = np.ones(k)*.3
                return np.zeros(k),np.ones(k,bool),np.ones(k)*.2,states
            with patch.object(p,'evaluate',side_effect=evaluate), patch.object(
                    Snapshot,'query',side_effect=lambda spheres,times: (np.full(len(times),lease),None)):
                result = p.final_gear_rejoin(x,None,x[5:11],scene,100.,ctx,controls,body,points,7,1.,.1,.1)
            predicted, observed = p.visual_rollouts
            np.testing.assert_array_equal(observed,flags)
            self.assertEqual(result is not None,any(flags))
            if result is not None:
                np.testing.assert_array_equal(predicted[observed][0],result[1][:,:3])

    def test_near_point_uses_one_yaw_on_both_sides_of_old_threshold(self):
        planner, reference = kernel(), frozen()
        context = tracking(reference)
        for distance in (.024, .026, .034, .041, .049, .0251, .0249):
            state = np.zeros(17); state[0] = distance
            scalar = planner.guide(state, reference, tracking=context)
            controls, _ = planner.proposals(state, reference, state[5:11],
                                            [(1., 0.)], tracking=context)
            np.testing.assert_array_equal(scalar, controls[0, 0, :2])
            self.assertAlmostEqual(scalar[0], -.9*distance)
            self.assertEqual(scalar[1], planner.limits['wmax'])

    def test_geometry_capture_hysteresis_scales_with_native_resume_radius(self):
        for resume in (.03, .05, .10):
            planner, reference = kernel(), frozen()
            state = np.zeros(17)
            context = tracking(reference, resume=resume)
            state[1] = 1.01*resume
            planner.guide(state, reference, tracking=context)
            self.assertTrue(planner._tracking_capture)
            state[1] = .80*resume
            planner.guide(state, reference, tracking=context)
            self.assertTrue(planner._tracking_capture)
            state[1] = .69*resume
            planner.guide(state, reference, tracking=context)
            self.assertFalse(planner._tracking_capture)
            state[1] = .99*resume
            planner.guide(state, reference, tracking=context)
            self.assertFalse(planner._tracking_capture)

    def test_explicit_reverse_gear_survives_zero_and_tiny_scaled_speeds(self):
        state = np.zeros(17)
        for gear in (-1, 1):
            for scale in (0., 1e-9, .001, .02, 1.):
                planner = kernel()
                reference = frozen((gear*.15, .02, .1))
                reference[:, 3] = gear*.2*scale
                context = tracking(reference, gear=gear)
                controls, _ = planner.proposals(state, reference, state[5:11],
                                                [(1., 0.)], tracking=context)
                self.assertGreater(gear*controls[0, 0, 0], 0., (gear, scale))
                self.assertLess(abs(controls[0, 0, 1]), planner.limits['wmax'])

    def test_forecast_stages_are_independent_and_do_not_advance_measured_stage(self):
        planner, reference = kernel(horizon=80), frozen((0., .06, 0.))
        state = np.zeros(17)
        modes = [(1., 0.), (0., 0.)]
        context = tracking(reference, horizon=planner.H)
        controls, _ = planner.proposals(state, reference, state[5:11], modes, tracking=context)
        self.assertTrue(np.any(controls[0, :, 0] > .001))
        np.testing.assert_array_equal(controls[1, :, 0], 0.)
        self.assertTrue(planner._tracking_capture, 'A predicted arrival is not measured arrival')
        again, _ = planner.proposals(state, reference, state[5:11], modes, tracking=context)
        np.testing.assert_array_equal(controls, again)
        reordered, _ = planner.proposals(state, reference, state[5:11], modes[::-1], tracking=context)
        np.testing.assert_array_equal(controls, reordered[::-1])

    def test_new_reference_or_gear_resets_measured_stage_but_phase_scale_do_not(self):
        for reset in ('goal', 'native', 'gear'):
            with self.subTest(reset=reset):
                planner, reference = kernel(), frozen((0., .06, 0.))
                state = np.zeros(17)
                context = tracking(reference)
                planner.guide(state, reference, tracking=context)
                self.assertTrue(planner._tracking_capture)
                state[1] = .02  # 4 cm inside capture hysteresis, outside exit.
                planner.previous = np.ones((planner.H, 8))
                context['base_samples'][:, 3] = .00000001
                planner.guide(state, reference, tracking=context)
                self.assertTrue(planner._tracking_capture)
                self.assertIsNotNone(planner.previous)
                if reset == 'gear': context['gear'] = -1
                else: context['identity'] = (reset, 'changed')
                planner.guide(state, reference, tracking=context)
                self.assertFalse(planner._tracking_capture)
                self.assertIsNone(planner.previous)

    def test_yaw_wrap_uses_short_rotation_and_equivalent_pi_representations(self):
        state = np.zeros(17); state[2] = np.pi-.04
        commands = []
        for yaw in (-np.pi+.03, np.pi+.03):
            reference = frozen((0., 0., yaw))
            commands.append(kernel().guide(state, reference, tracking=tracking(reference)))
        np.testing.assert_allclose(commands[0], [0., 1.8*.07], atol=1e-14)
        np.testing.assert_allclose(commands[0], commands[1], atol=1e-14)

    def test_frozen_pose_recovers_both_native_clock_conditions_in_closed_loop(self):
        for gear in (-1, 1):
            for yaw in (0., np.pi-.03, -np.pi+.03):
                with self.subTest(gear=gear, yaw=yaw):
                    planner = kernel()
                    state = np.zeros(17); state[2] = wrap(yaw+.8)
                    state[3:5] = [gear*.025, -.05]
                    heading = np.array([np.cos(yaw), np.sin(yaw)])
                    lateral = np.array([-heading[1], heading[0]])
                    target = gear*.15*heading+.06*lateral
                    reference = frozen((*target, yaw))
                    context = tracking(reference, gear=gear)
                    for cycle in range(600):
                        command = planner.guide(state, reference, tracking=context)
                        for _ in range(2):
                            state, _ = planner._advance_base(state, np.r_[command, np.zeros(6)], .05)
                        if (np.linalg.norm(state[:2]-target) <= .05
                                and abs(wrap(state[2]-yaw)) <= .15): break
                    else:
                        self.fail('Frozen pose never reached both native clock recovery thresholds')

    def test_real_plan_retains_collision_and_lease_braking_checks(self):
        planner, state = kernel(), np.zeros(17)
        reference = frozen((-.15, 0., 0.)); context = tracking(reference, gear=-1)
        result, _ = planner.plan(state, reference, state[5:11], Scene(), 100., tracking=context)
        self.assertIsNotNone(result)
        self.assertLess(result[0][0, 0], 0.)
        self.assertTrue(planner.lease_brake(state, result[0], Scene(), 100.)[0])
        self.assertFalse(planner.lease_brake(state, result[0], Scene(-1.), 100.)[0])
        result, _ = planner.plan(state, reference, state[5:11], Scene(-1.), 100., tracking=context)
        self.assertIsNone(result)

    def test_ordinary_guide_and_proposals_keep_pre_fix_numerical_outputs(self):
        # Golden base controls from the saved pre-fix source, with NumPy plant.
        planner, state = kernel(horizon=4), np.zeros(17)
        state[:5] = [.1, -.03, 2.8, .01, -.02]
        reference = np.c_[np.linspace(0., .5, 11), .08*np.sin(np.linspace(0., 1., 11)),
                          np.linspace(.1, .3, 11), np.full(11, -.06)]
        np.testing.assert_allclose(planner.guide(state, reference),
                                   [-.04054686399765087, .35], atol=1e-15, rtol=0.)
        controls, _ = planner.proposals(state, reference, state[5:11], [(1., 0.), (.65, .2)])
        expected = np.array([
            [[-.04054686399765087, .35], [-.04057570086582901, .35],
             [-.04066947298167536, .35], [-.04082747258770803, .35]],
            [[-.022052047102965714, .35], [-.02207891918563483, .35],
             [-.022165446812282493, .35], [-.022311076061647565, .35]]])
        np.testing.assert_allclose(controls[:, :, :2], expected, atol=1e-15, rtol=0.)


class DeliveredCorridorTests(unittest.TestCase):
    def setUp(self):
        self.start_pass()

    def start_pass(self):
        from scipy.spatial import cKDTree
        from active_arm_mppi import Snapshot
        self.now = 20.
        k = kernel(horizon=20)
        k.model.fixed_spheres = np.array([[0.,0.,0.,.01]])
        self.adapter = NativeReferenceAdapter(k,k,clock=lambda:self.now,continue_observed_detour=True)
        self.adapter.feed_goal(phases.goal(),10.01)
        self.adapter.feed_trajectory(phases.trajectory(),10.11)
        self.progress(.2)
        h=np.zeros(32)
        h[[3,4,8,9,10,11,15,16,18,19,28]]=[self.now,1.,0.,-1.,-.4,.05,.4,1.5,self.now,1.,1.]
        xyz=np.array([[x,0.,z] for x in np.linspace(1.15,1.32,5) for z in (0.,.05,.1)])
        self.scene=Snapshot(h,np.ones((60,60,30)),[(np.zeros(3),cKDTree(xyz))],True,(7,))
        self.state=np.zeros(17)
        self.state[:2]=[1.04,-.34]
        self.adapter.mark_detour_delivered(self.now,self.scene,self.state,'right',7)
        self.state[0]=1.235
        self.assertEqual(self.guidance()['stage'],'pass_tail')

    def progress(self, phase, skew=0.):
        return self.adapter.feed_progress(phases.progress(self.now+skew,phase=phase,scale=.1),self.now)

    def guidance(self):
        return self.adapter.pass_guidance_at(self.now,self.scene,self.state)

    def interrupted(self):
        self.now+=.01
        original=self.adapter.revision
        self.assertEqual(self.progress(.201,skew=.02),'invalid')
        self.assertEqual(self.adapter.revision,original+1)
        self.assertIsNone(self.guidance())
        self.now+=.045
        self.assertEqual(self.progress(.205),'accepted')
        self.assertIsNone(self.guidance())  # old scan cannot re-authorize the corridor
        self.scene.header[[3,18]]=self.now

    def test_confirmed_new_parallel_delivery_at_rear_preserves_measured_entry_only(self):
        from dataclasses import replace
        for case in ('confirmed','no_delivery','moving','later_scan','new_side','excess_uncertainty'):
            with self.subTest(case=case):
                self.start_pass()
                self.state[0]=1.37
                self.assertEqual(self.guidance()['stage'],'pass_tail')
                old_entry=self.adapter.delivered_pass['entry'].copy()
                tree=self.scene.groups[0][1]
                self.scene.stationary_since={7:(self.now-1.,(tree.mins[:2],tree.maxes[:2]))}
                self.interrupted()
                self.now+=.005
                self.adapter.feed_progress(phases.progress(self.now,phase=.205,scale=0.),self.now)
                self.scene.header[[3,18]]=self.now
                self.state[0]=1.382
                self.assertIsNone(self.guidance())  # First rejoin was never authorized.
                if case=='no_delivery': continue
                if case=='moving':
                    self.scene=replace(self.scene,groups=[(np.array([.25,0.,0.]),tree)],stationary_since={})
                if case=='excess_uncertainty':
                    self.scene.header[26]=.8
                if case=='later_scan':
                    self.scene.header[18]+=.5
                side='left' if case=='new_side' else 'right'
                self.adapter.mark_detour_delivered(self.now,self.scene,self.state,side,7)
                if case=='confirmed':
                    np.testing.assert_array_equal(self.adapter.delivered_pass['entry'],old_entry)
                    self.assertNotIn('rejoin', self.adapter.delivered_pass)
                    self.assertEqual(self.guidance()['stage'],'rejoin')
                else:
                    self.assertIsNone(self.guidance())

    def enable_measured_rejoin(self):
        tree=self.scene.groups[0][1]
        self.scene.stationary_since={7:(self.now-1.,(tree.mins[:2],tree.maxes[:2]))}
        self.state[0]=1.39
        g=self.guidance()
        self.assertEqual(g['stage'],'rejoin')
        self.adapter.mark_pass_stage_delivered(self.now,self.scene,self.state,g)

    def test_tail_band_requires_issued_return_and_measured_stationary_clearance(self):
        self.state[0]=1.36
        self.assertEqual(self.guidance()['stage'],'pass_tail')
        self.enable_measured_rejoin()
        self.state[0]=1.36  # rear clears the person, within the one-cell longitudinal band
        self.assertEqual(self.guidance()['stage'],'rejoin')
        self.state[0]=1.32  # person reaches the actual swept rear
        self.assertEqual(self.guidance()['stage'],'pass_tail')
        self.state[0]=1.36
        self.scene.header[26]=.3  # lateral reserve cannot cover the prediction uncertainty
        self.assertEqual(self.guidance()['stage'],'pass_tail')
        self.scene.header[26]=0.
        self.scene.groups[0][0][0]=.1  # visibly moving
        self.assertEqual(self.guidance()['stage'],'pass_tail')
        self.scene.groups[0][0][0]=0.
        self.scene.track_ids=(7,8)
        self.scene.groups*=2
        self.assertIsNone(self.guidance())
        self.assertIsNone(self.adapter.delivered_pass)

    def test_frozen_phase_behind_published_return_requests_a_new_route(self):
        from unittest.mock import patch
        self.now += .01
        self.adapter.feed_progress(phases.progress(self.now,phase=.2,scale=0.),self.now)
        self.scene.header[[3,18]] = self.now
        self.enable_measured_rejoin()
        k = self.adapter.navigation
        generic = (np.zeros((k.H,8)),np.tile(self.state,(k.H+1,1)))
        def solve(selection=None):
            info = dict(mode='nominal')
            if selection is not None:
                info['selection'] = selection
            with patch.object(k,'plan',return_value=(generic,info)):
                return self.adapter.plan(self.state,None,None,self.scene,self.now)

        result, info = solve()
        self.assertIsNone(result)
        self.assertEqual(info['reference_status'],'frozen_reference_behind_delivered_pass')
        for selection in ('detour_rejoin','obstruction_arc','obstruction_retreat','obstruction_yield'):
            self.assertIsNotNone(solve(selection)[0])
        # A normal pause near the timed pose, and a clock that resumes on this
        # very same curve, still use native tracking.
        self.state[0] = 1.05
        self.assertIsNotNone(solve()[0])
        self.state[0] = 1.39
        self.now += .01
        self.adapter.feed_progress(phases.progress(self.now,phase=.201,scale=1.),self.now)
        self.assertIsNotNone(solve()[0])

    def test_frozen_return_guard_respects_reverse_gear_and_route_identity(self):
        adapter = self.adapter
        block, phase = 0, .2
        sample = np.array([1.,0.,0.,0.])
        adapter.native.gears[block] = -1
        adapter.frozen_rejoin = (adapter._pass_curve_key(block),phase)
        self.state[0] = .8
        self.assertTrue(adapter.frozen_reference_behind(self.state,block,phase,0.,sample))
        self.state[0] = 1.2
        self.assertFalse(adapter.frozen_reference_behind(self.state,block,phase,0.,sample))
        self.state[0] = .8
        self.assertFalse(adapter.frozen_reference_behind(self.state,block,phase+.02,0.,sample))
        adapter.feed_trajectory(phases.trajectory(start=self.now+.2),self.now)
        self.assertFalse(adapter.frozen_reference_behind(self.state,block,phase,0.,sample))
        adapter.finish()
        self.assertIsNone(adapter.frozen_rejoin)

    def test_rejoin_after_revision_uses_whole_footprint_for_a_diagonal_rear_track(self):
        for may_clear in (True, False):
            self.start_pass()
            self.enable_measured_rejoin()
            self.state[0] = 1.65
            guidance = self.guidance()
            self.assertEqual(guidance['stage'], 'rejoin')
            self.adapter.mark_pass_stage_delivered(self.now, self.scene, self.state, guidance)
            spheres = self.adapter.navigation.spheres(self.state[None])[0]
            points = self.scene.groups[0][1].data[:, :2]
            lateral = points[:, 1].min() - (spheres[:, 1] + spheres[:, 3]).max()
            horizontal = np.linalg.norm(spheres[:, None, :2] - points[None, :, :], axis=2)
            nearest = np.min(horizontal - spheres[:, 3, None])
            self.assertGreater(nearest, lateral + .05)
            required = .5 * (lateral + nearest) if may_clear else nearest + .01
            self.scene.header[25] = required - 2. * self.scene.header[11]
            self.interrupted()
            fresh = self.guidance()
            if may_clear:
                self.assertEqual(fresh['stage'], 'rejoin')
            else:
                self.assertIsNone(fresh)

    def test_new_progress_cannot_restore_an_unissued_or_expired_return(self):
        self.enable_measured_rejoin()
        self.interrupted()
        self.state[0]=1.38
        self.assertEqual(self.guidance()['stage'],'rejoin')
        for _ in range(5):
            self.now+=.1
            self.progress(.206)
        self.scene.header[[3,18]]=self.now
        self.state[0]=1.36
        self.assertEqual(self.guidance()['stage'],'pass_tail')
        self.start_pass()
        self.state[0]=1.39
        self.assertEqual(self.guidance()['stage'],'rejoin')
        self.interrupted()
        self.assertIsNone(self.guidance())

    def test_matching_new_scan_and_advancing_same_curve_resume_only_a_new_plan(self):
        self.interrupted()
        proof=self.guidance()
        self.assertEqual((proof['stage'],proof['side']),('pass_tail','right'))
        self.assertEqual(self.adapter.delivered_pass['identity'][0],self.adapter.revision)
        self.scene.distance.fill(-1.)
        result,_=self.adapter.plan(self.state,None,None,self.scene,self.now)
        self.assertIsNone(result)  # Even a recovered pass still needs a safe sweep and brake.

    def test_invalidation_with_different_track_or_ambiguous_scene_discards_pass(self):
        from dataclasses import replace
        for ids in ((8,), (7,8)):
            self.start_pass()
            self.interrupted()
            self.scene=replace(self.scene,track_ids=ids,groups=self.scene.groups*len(ids))
            self.assertIsNone(self.guidance())
            self.assertIsNone(self.adapter.delivered_pass)

    def test_shifted_surface_or_discontinuous_pose_or_missing_scan_cannot_rebind(self):
        from dataclasses import replace
        from scipy.spatial import cKDTree
        self.interrupted()
        original=self.scene
        self.scene=replace(original,track_ids=(),groups=[])
        self.assertIsNone(self.guidance())
        self.scene=original
        self.state[0]+=.3
        self.assertIsNone(self.guidance())
        self.state[0]-=.3
        velocity,tree=original.groups[0]
        self.scene=replace(original,groups=[(velocity,cKDTree(tree.data+[.25,0.,0.]))])
        self.assertIsNone(self.guidance())
        self.assertIsNone(self.adapter.delivered_pass)

    def test_progress_reversal_during_a_gap_cannot_be_hidden_by_later_recovery(self):
        self.now+=.01
        self.assertEqual(self.progress(.201,skew=.02),'invalid')
        self.now+=.03
        self.assertEqual(self.progress(.19),'accepted')  # subsequent plan uses current controller phase
        self.assertIsNone(self.adapter.delivered_pass)
        self.now+=.01
        self.assertEqual(self.progress(.20),'accepted')
        self.scene.header[[3,18]]=self.now
        self.assertIsNone(self.guidance())

    def test_ambiguous_route_projection_and_reversed_stale_packet_cannot_rebind(self):
        self.interrupted()
        lo = int(self.adapter.delivered_pass['start'])
        hi = int(self.adapter.delivered_pass['end'])
        middle = (lo+hi)//2
        path = self.adapter.native.refs[0]
        path[lo:hi+1,:2] = self.state[:2]
        path[middle,0] += 1.
        self.assertIsNone(self.guidance())

        self.start_pass()
        self.now+=.01
        self.assertEqual(self.progress(.2,skew=.02),'invalid')
        self.now+=.01
        self.assertEqual(self.progress(.1,skew=.02),'invalid')
        self.assertIsNone(self.adapter.delivered_pass)

    def test_lost_feedback_expired_scan_cancel_goal_append_and_future_splice_invalidate(self):
        for change in ('feedback_gap','expired_scan','abort','goal','append','future'):
            self.start_pass()
            self.interrupted()
            if change=='feedback_gap':
                self.now+=.35
                self.progress(.206)
                self.scene.header[[3,18]]=self.now
            elif change=='expired_scan':
                self.scene.header[18]-=2.
            elif change=='abort':
                msg=phases.trajectory()
                msg.action=2
                self.adapter.feed_trajectory(msg,self.now)
            elif change=='goal':
                self.adapter.feed_goal(phases.goal(self.now),self.now)
            elif change=='append':
                self.assertEqual(self.adapter.feed_trajectory(phases.trajectory(ident=2,x=1.4,gear=-1),self.now),'append')
            else:
                self.assertEqual(self.adapter.feed_trajectory(phases.trajectory(start=self.now+.2),self.now),'replace')
            with self.subTest(change=change):
                self.assertIsNone(self.guidance())


class AdapterTrackingTests(unittest.TestCase):
    def test_fresh_tail_and_bounded_rejoin_after_measured_pass_only(self):
        from scipy.spatial import cKDTree
        from active_arm_mppi import Snapshot
        k = kernel(horizon=20)
        k.model.fixed_spheres=np.array([[0.,0.,0.,.01]])
        now = 20.
        adapter = NativeReferenceAdapter(k,k,clock=lambda:now,continue_observed_detour=True)
        adapter.feed_goal(phases.goal(),10.01)
        adapter.feed_trajectory(phases.trajectory(),10.11)
        adapter.feed_progress(phases.progress(now,phase=.2,scale=0.),now)
        h=np.zeros(32)
        h[[3,4,8,9,10,11,15,16,18,19,28]]=[now,1.,0.,-1.,-.4,.05,.4,1.5,now,1.,1.]
        obstacle=cKDTree([[1.15,0.,0.],[1.32,.03,0.]])
        field=Snapshot(h,np.ones((60,60,30)),[(np.zeros(3),obstacle)],True,(7,))
        state=np.zeros(17)
        state[:2]=[1.04,-.34]
        self.assertIsNone(adapter.pass_guidance_at(now,field,state))
        adapter.mark_detour_delivered(now,field,state,'right',7)
        self.assertIsNone(adapter.pass_guidance_at(now,field,state))
        state[0]=1.235
        guidance=adapter.pass_guidance_at(now,field,state)
        self.assertEqual(guidance['stage'],'pass_tail')
        self.assertAlmostEqual(guidance['target'][1],state[1])
        # The native route bends inward while the measured rear still lies
        # next to this track. A pass may keep its measured safe heading until
        # clear; the same curved route becomes the rejoin target afterwards.
        path=adapter.native.refs[0]
        old_path=path.copy()
        path[:,1]=.4*(path[:,0]-state[0])
        inside_curve=adapter.pass_guidance_at(now,field,state)
        self.assertEqual(inside_curve['stage'],'pass_tail')
        self.assertAlmostEqual(inside_curve['target'][1],state[1])
        self.assertAlmostEqual(inside_curve['yaw'],0.)
        clear_curve=adapter.pass_guidance_at(now,Snapshot(h,field.distance,[],True,()),state)
        self.assertEqual(clear_curve['stage'],'rejoin')
        self.assertGreater(clear_curve['target'][1],state[1]+.05)
        path[:]=old_path
        adapter.base_speed_limit=.04
        result,info=adapter.plan(state,None,None,field,now)
        self.assertEqual(info['selection'],'detour_rejoin')
        self.assertGreater(result[0][0,0],0.)
        self.assertLessEqual(result[0][0,0],.04)
        np.testing.assert_allclose(np.asarray(info['native_base_samples'])[:,0],1.04)
        # Losing the measured track authorizes only a fresh geometric return
        # to the still-active gear. Empty/stale snapshots cannot revive it.
        clear=Snapshot(h.copy(),field.distance,[],True,())
        rejoin=adapter.pass_guidance_at(now,clear,state)
        self.assertEqual(rejoin['stage'],'rejoin')
        self.assertGreater(rejoin['target'][0],state[0])
        self.assertLessEqual(rejoin['target'][0],1.4+1e-12)
        self.assertAlmostEqual(rejoin['target'][1],0.)
        clear.header[3]-=1.
        self.assertIsNone(adapter.pass_guidance_at(now,clear,state))
        state[0]=1.39
        self.assertEqual(adapter.pass_guidance_at(now,field,state)['stage'],'rejoin')
        adapter.feed_trajectory(phases.trajectory(start=20.4),now)
        self.assertIsNone(adapter.pass_guidance_at(now,field,state))
        abort=phases.trajectory()
        abort.action=2
        adapter.feed_trajectory(abort,now)
        self.assertIsNone(adapter.delivered_pass)

    def setUp(self):
        self.standby, self.navigation = phases.Kernel(), phases.Kernel()
        self.adapter = NativeReferenceAdapter(self.standby, self.navigation, resume_distance=.06)
        self.adapter.feed_goal(phases.goal(), 10.01)
        self.adapter.feed_trajectory(phases.trajectory(gear=-1), 10.11)

    def plan(self, stamp, phase=.4, scale=0.):
        self.adapter.feed_progress(phases.progress(stamp, phase=phase, scale=scale), stamp)
        result, _ = self.adapter.plan(np.zeros(17), np.zeros((2, 4)), np.zeros(6), None, stamp)
        self.assertIsNotNone(result)
        return self.navigation.tracking_calls[-1]

    def test_reverse_gear_is_separate_from_scaled_velocity_and_tracking_identity(self):
        first = self.plan(20.)
        self.assertEqual(first['gear'], -1)
        self.assertEqual(first['resume_distance'], .06)
        np.testing.assert_array_equal(self.navigation.calls[-1][0][:, 3], 0.)
        self.assertEqual(self.plan(20.1)['identity'], first['identity'])
        advanced = self.plan(20.2, phase=.401)
        self.assertEqual(advanced['identity'], first['identity'])
        moving = self.plan(20.3, phase=.401, scale=1e-9)
        self.assertEqual(moving['identity'], first['identity'])
        self.assertEqual(moving['gear'], -1)
        self.assertTrue(np.all(self.navigation.calls[-1][0][:, 3] < 0.))

    def test_standby_keeps_its_original_plan_signature(self):
        self.adapter.finish()
        result, _ = self.adapter.plan(np.zeros(17), frozen(), np.zeros(6), None, 20.)
        self.assertIsNotNone(result)
        self.assertIsNone(self.standby.tracking_calls[-1])


if __name__ == '__main__':
    unittest.main()

"""Rolling local obstacle avoidance with the navigation model; no ROS graph."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from test_mppi_frozen_guidance import frozen, kernel, tracking
from active_arm_mppi import Snapshot


class RollingDetourTests(unittest.TestCase):
    def setUp(self):
        self.planner = kernel(horizon=20)
        self.planner.limits.update(vmax=.25, accel=.25, angular_accel=.8)
        self.planner.model.fixed_spheres = np.array([[0., 0., 0., .05]])
        self.state = np.zeros(17)
        self.reference = frozen((0., 0., 0.))
        self.context = tracking(self.reference, horizon=20)
        geometry = self.context['base_samples'].copy()
        geometry[:, 0] = .2*self.planner.dt*np.arange(len(geometry))
        geometry[:, 3] = .2
        self.context.update(detour_geometry=geometry, base_speed_limit=.2,
                            local_route_track=(7, (.45, 0.)))
        points = [[.45,-.06,0.], [.45,.06,.12], [.48,0.,.15]]
        self.tree = cKDTree(points)
        self.header = np.zeros(32)
        self.header[[4,8,9,10,11,15,16,19,26,28]] = [1.,-1.,-1.,-.4,.05,.4,1.5,1.,.04,1.]

    def step(self, now, vy, side):
        self.header[[3,18]] = now
        snapshot = Snapshot(self.header.copy(), np.ones((65,65,40)),
                            [(np.array([0., vy, 0.]), self.tree)], True, (7,))
        self.context['observed_detour_side'] = side
        return self.planner.plan(self.state, self.reference, self.state[5:11],
                                 snapshot, now, tracking=self.context)

    def matched_approach(self, distance, lateral, span, uncertainty, gear=1):
        # 20 x 0.15 s, the same control horizon as the real prediction launch.
        self.planner.dt = .15
        self.planner.collision_dt = .05
        self.planner.collision_substeps = 3
        self.state[2] = 0. if gear == 1 else np.pi
        self.reference = frozen((0., 0., self.state[2]))
        context = tracking(self.reference, horizon=20, gear=gear)
        geometry = context['base_samples'].copy()
        geometry[:,0] = .2*self.planner.dt*np.arange(len(geometry))
        geometry[:,3] = gear*.2
        context.update(detour_geometry=geometry, base_obstruction=(distance,lateral),
                       local_track_id=7, base_speed_limit=.2)
        self.planner.model.fixed_spheres[0,3] = .14
        base_spheres = self.planner.model.body_spheres_batch
        def measured_spheres(joints, pose):
            result = base_spheres(joints,pose)
            result[:,:,3] = .14
            return result
        self.planner.model.body_spheres_batch = measured_spheres
        tree = cKDTree([[distance, y, z] for y in (lateral,lateral+span)
                        for z in (0., .12, .25, .4)])
        self.header[[3,18,26]] = [100.,100.,uncertainty]
        scene = Snapshot(self.header.copy(), np.ones((65,65,40)),
                         [(np.zeros(3),tree)], True, (7,))
        return context, scene

    def test_open_floor_prefers_a_translating_ordinary_arc_when_both_widths_are_safe(self):
        context, scene = self.matched_approach(1.20,-.25,.20,.12)
        result, info = self.planner.obstruction_arcs(
            self.state,self.reference,self.state[5:11],scene,100.,context)
        search = info['base_obstruction_search']
        self.assertFalse(search['outward_map_limited'])
        self.assertTrue(all(search['valid'][1:7]))
        self.assertIn(search['arc_template'], (1,2,3,4))
        self.assertGreater(result[0][0,0], .01)
        # The soft goal uses body radius, one map cell and half the observed
        # width. A larger uncertainty must still affect hard collision checks.
        self.assertAlmostEqual(search['desired_miss_m'], .14+.05+.10)
        scene.header[26] = .25
        _, info = self.planner.obstruction_arcs(
            self.state,self.reference,self.state[5:11],scene,100.,context)
        inflated = info['base_obstruction_search']
        self.assertEqual(inflated['desired_miss_m'], search['desired_miss_m'])
        self.assertNotEqual(inflated['valid'], search['valid'])

    def test_outer_only_approach_rolls_forward_or_backward_on_a_diagonal(self):
        for gear, span in ((1,.20),(-1,-.20)):
            with self.subTest(gear=gear):
                self.setUp()
                context, scene = self.matched_approach(.75,0.,span,.12,gear)
                start_yaw = self.state[2]
                self.planner._tracking_key = context['identity']
                angles = []
                for i in range(22):
                    now = 100.+i*self.planner.dt
                    scene.header[[3,18]] = now
                    result, info = self.planner.obstruction_arcs(
                        self.state,self.reference,self.state[5:11],scene,now,context)
                    search = info['base_obstruction_search']
                    if i == 0:
                        self.assertFalse(any(search['valid'][1:5]))
                        self.assertGreater(gear*result[0][0,0], 0.)
                    self.assertIn(search['arc_template'], (5,6))
                    self.assertTrue(search['valid'][search['arc_template']])
                    control = result[0][0]
                    self.assertTrue(self.planner.lease_brake(self.state,result[0],scene,now)[0])
                    self.planner.note_delivered_arc(search,self.state,now)
                    self.planner.last_published_base = (now,tuple(control[:2]))
                    self.state = self.planner.advance(self.state[None],control[None])[0]
                    delta = self.state[2]-start_yaw
                    angles.append(np.arctan2(np.sin(delta),np.cos(delta)))
                self.assertLess(max(np.abs(angles)), np.deg2rad(57.))
                self.assertGreater(self.state[0], .04)
                self.assertLess(span*self.state[1], 0.)

    def test_mirrored_outer_wall_selects_the_open_side_even_with_two_safe_sweeps(self):
        y = self.header[9]+(.5+np.arange(65))*self.header[11]
        self.header[[3,18]] = 100.
        self.planner.model.fixed_spheres[0,3] = .14
        make_body = self.planner.model.body_spheres_batch
        def measured_body(q, pose):
            spheres = make_body(q,pose)
            spheres[:,:,3] = .14
            return spheres
        self.planner.model.body_spheres_batch = measured_body
        for wall_side, expected in ((1.,'right'),(-1.,'left')):
            with self.subTest(wall=wall_side):
                field = np.broadcast_to(np.maximum(0.,.32-wall_side*y)[None,:,None],(65,65,40))
                scene = Snapshot(self.header.copy(),field,[(np.zeros(3),self.tree)],True,(7,))
                _, info = self.planner.plan(self.state,self.reference,self.state[5:11],scene,100.,
                                            tracking=self.context.copy())
                report = info['base_obstruction_search']
                self.assertTrue(report['outward_map_limited'])
                self.assertTrue(all(report['valid'][3:7]))
                self.assertEqual(info['selected_family'],expected)
                self.assertTrue(report['valid'][report['arc_template']])

    def test_tail_turns_towards_route_only_with_outer_constraint_and_inner_reserve(self):
        from test_mppi_frozen_guidance import DeliveredCorridorTests
        case = DeliveredCorridorTests()
        case.start_pass()
        original = case.guidance()
        y0 = case.state[1]
        self.assertAlmostEqual(original['target'][1],y0)
        y = case.scene.header[9]+(.5+np.arange(case.scene.distance.shape[1]))*case.scene.header[11]
        case.scene.distance[:] = np.maximum(0.,y+.38)[None,:,None]
        constrained = case.guidance()
        self.assertEqual(constrained['stage'],'pass_tail')
        self.assertGreater(constrained['target'][1],y0)
        self.assertLess(constrained['target'][1],0.)
        case.scene.header[26] = .25
        self.assertAlmostEqual(case.guidance()['target'][1],y0)

    def test_blocked_tail_correction_retains_a_checked_parallel_action(self):
        self.header[[3,18]] = 100.
        scene = Snapshot(self.header.copy(),np.ones((65,65,40)),[],True,())
        self.context.pop('local_route_track')
        guidance = dict(stage='pass_tail',track_id=7,side='left',target=[.4,-.10],
                        parallel_target=[.4,0.],speed=.20,yaw=0.,remaining=.42)
        self.context['pass_guidance'] = guidance
        evaluate = self.planner.evaluate
        def block_inward(*args,**kwargs):
            costs,valid,gaps,states = evaluate(*args,**kwargs)
            self.assertEqual(len(valid),5)
            self.assertLess(states[0,-1,1],states[2,-1,1])
            valid[:2] = False
            return costs,valid,gaps,states
        with patch.object(self.planner,'evaluate',side_effect=block_inward):
            _,info = self.planner.plan(self.state,self.reference,self.state[5:11],scene,100.,
                                       tracking=self.context)
        self.assertEqual(info['selection'],'detour_rejoin')
        self.assertTrue(info['pass_guidance']['parallel_fallback'])
        self.assertEqual(info['pass_guidance']['target'],guidance['parallel_target'])

    def test_failed_guidance_batch_remains_visible_before_nominal_search(self):
        self.header[[3,18]] = 100.
        scene = Snapshot(self.header.copy(),np.ones((65,65,40)),[],True,())
        self.context.pop('local_route_track')
        self.context['pass_guidance'] = dict(stage='pass_tail',track_id=7,side='left',target=[.4,-.10],
            parallel_target=[.4,0.],speed=.20,yaw=0.,remaining=.42)
        p = self.planner
        p.collect_search_batches = p.capture_rollouts = True
        evaluate = p.evaluate
        guidance_paths = []
        def reject_guidance(*args,**kwargs):
            costs,valid,gaps,states = evaluate(*args,**kwargs)
            if not guidance_paths:
                self.assertEqual(len(valid),5)
                valid[:-1] = False
                guidance_paths.extend(states[:-1,:,:3])
            return costs,valid,gaps,states
        with patch.object(p,'evaluate',side_effect=reject_guidance):
            _,info = p.plan(self.state,self.reference,self.state[5:11],scene,100.,tracking=self.context)
        self.assertNotEqual(info.get('selection'),'detour_rejoin')
        paths, flags = p.visual_rollouts
        np.testing.assert_array_equal(paths[:4],guidance_paths)
        np.testing.assert_array_equal(flags[:4],np.zeros(4,dtype=bool))
        self.assertTrue(np.any(flags[4:]))

    def test_reversing_track_reopens_both_sides_and_keeps_the_issued_command_continuous(self):
        # Same obstacle, same measured position; use its fresh signed motion.
        left, info = self.step(100., -.30, -1.)
        self.assertEqual(info['selected_family'], 'left')
        report = info['base_obstruction_search']
        self.assertFalse(report['outward_map_limited'])
        self.assertTrue(all(report['valid'][1:5]))
        self.assertLess(report['encounter_xy'][1], report['hit_xy'][1])
        self.assertGreater(left[0][0,0], .01)
        self.planner.note_delivered_arc(report, self.state, 100.)
        self.planner.last_published_base = (100., tuple(left[0][0,:2]))
        self.state[3:5] = left[0][0,:2]
        # Both directions remain feasible after the track reverses. The old
        # direction must not be an eligibility gate for the opposite curve.
        right, updated = self.step(100.1, .30, 1.)
        self.assertEqual(updated['selected_family'], 'right')
        report = updated['base_obstruction_search']
        self.assertTrue(all(report['valid'][1:5]))
        self.assertGreater(report['encounter_xy'][1], report['hit_xy'][1])
        self.assertGreaterEqual(right[0][0,0], 0.)
        delta = right[0][0,:2]-left[0][0,:2]
        self.assertLessEqual(abs(delta[0]), self.planner.limits['accel']*.1+1.e-9)
        self.assertLessEqual(abs(delta[1]), self.planner.limits['angular_accel']*.1+1.e-9)
        self.assertLess(right[0][0,1], left[0][0,1])

    def surface_decision(self, move=0., prior_id=7, safe_left=True, sparse=False, wider_right=False,
                         prior_v=.13):
        # A full-height observed surface with resolved left and right edges.
        points = np.array([[.45,y,z] for y in np.linspace(-.16,.16,7)
                           for z in (0.,.10,.20,.30,.40)])
        self.tree = cKDTree(points)
        _, info = self.step(100.,-.30,1.)
        self.assertEqual(info['selected_family'],'left')
        self.planner.note_delivered_arc(info['base_obstruction_search'],self.state,100.)
        # The intervening scan was observed while the vehicle yielded. Seeing
        # it must not count as delivering any new side or as movement by itself.
        self.planner.unsupported_lateral_motion((self.context['identity'],prior_id),100.15,
            np.array([0.,prior_v]),self.tree,np.array([0.,1.]),.4,.05)
        self.tree = cKDTree((points[::5] if sparse else points)+[0.,move,0.])
        if not safe_left or wider_right:
            evaluate = self.planner.evaluate
            def tested_corridors(state,controls,*args,**kwargs):
                cost,valid,gaps,paths = evaluate(state,controls,*args,**kwargs)
                if len(controls) == 8:
                    left = [1,3,5]
                    if safe_left:
                        self.planner.last_external_gaps[left] = .05
                    else:
                        valid[left] = False
                        gaps[left] = self.planner.last_external_gaps[left] = -.08
                return cost,valid,gaps,paths
            self.planner.evaluate = tested_corridors
        _, info = self.step(100.35,.32,1.)
        return info['selected_family'], info['base_obstruction_search']

    def test_velocity_without_supported_surface_displacement_retains_a_clear_side(self):
        side,report = self.surface_decision()
        self.assertEqual(side,'left')
        self.assertTrue(report['held_side_without_measured_shift'])
        # Collision checking and encounter prediction still use the full speed.
        self.assertAlmostEqual(report['encounter_xy'][1]-report['hit_xy'][1],
                               .32*report['encounter_age_s'])

    def test_resolved_edges_can_disprove_an_isolated_velocity_after_a_skipped_scan(self):
        side,report = self.surface_decision(prior_v=0.)
        self.assertEqual(side,'left')
        self.assertTrue(report['held_side_without_measured_shift'])

    def test_opposing_velocity_samples_do_not_claim_a_stationary_surface(self):
        side,report = self.surface_decision(prior_v=-.13)
        self.assertEqual(side,'right')
        self.assertNotIn('held_side_without_measured_shift',report)

    def test_resolved_motion_after_a_zero_report_still_switches_immediately(self):
        side,report = self.surface_decision(move=.084,prior_v=0.)
        self.assertEqual(side,'right')
        self.assertNotIn('held_side_without_measured_shift',report)

    def test_measured_reverse_motion_can_switch_immediately(self):
        side,report = self.surface_decision(move=.084)
        self.assertEqual(side,'right')
        self.assertNotIn('held_side_without_measured_shift',report)

    def test_false_velocity_cannot_hold_the_only_blocked_side(self):
        side,report = self.surface_decision(safe_left=False)
        self.assertEqual(side,'right')
        self.assertFalse(any(report['valid'][1:6:2]))

    def test_wider_validated_corridor_outranks_surface_consistency(self):
        side,report = self.surface_decision(wider_right=True)
        self.assertEqual(side,'right')
        self.assertNotIn('held_side_without_measured_shift',report)

    def test_new_track_id_cannot_inherit_stationary_edges(self):
        side,report = self.surface_decision(prior_id=9)
        self.assertEqual(side,'right')
        self.assertNotIn('held_side_without_measured_shift',report)

    def test_sparse_recent_surface_gives_no_velocity_contradiction(self):
        side,report = self.surface_decision(sparse=True)
        self.assertEqual(side,'right')
        self.assertNotIn('held_side_without_measured_shift',report)

    def test_unassigned_track_generic_escape_still_slews_from_the_issued_command(self):
        # At first sight the track may have no certified route hit. By the end
        # of the preview a translating wall closes both parking and advancing.
        class ApproachingWall:
            groups = [(np.array([-.2,0.,0.]),None)]
            def query(self,spheres,times):
                gap = .09-.065*(times-10.)-spheres[:,0,0]
                return gap,np.zeros_like(gap)
        self.context['base_samples'] = self.context['detour_geometry']
        del self.context['local_route_track'], self.context['detour_geometry']
        self.state[3] = .05
        self.planner.last_published_base = (9.94,(.05,0.))
        result, info = self.planner.plan(self.state,self.reference,self.state[5:11],
                                         ApproachingWall(),10.,tracking=self.context)
        self.assertEqual(info['mode'],'whole_body_fallback')
        self.assertIsNotNone(result)
        self.assertGreaterEqual(result[0][0,0],.05-.06*self.planner.limits['accel']-1.e-9)
        self.assertLess(np.min(result[0][:,0]),-.01)

    def test_retreat_requires_a_collision_free_braking_tail(self):
        self.header[[3,18]] = 10.
        snapshot = Snapshot(self.header.copy(), np.ones((65,65,40)),
                            [(np.array([-.05,0.,0.]),self.tree)], True, (7,))
        self.context.update(base_obstruction=(.45,0.),local_track_id=7)
        def step(block_tail):
            def query(spheres,times):
                # Straight, parking and every forward curve get overtaken.
                gap = .11-.085*(times-10.)-spheres[:,0,0]
                if block_tail:
                    gap = np.where(times>10.+self.planner.H*self.planner.dt,-.02,gap)
                return gap,np.zeros_like(gap)
            snapshot.query = query
            return self.planner.obstruction_arcs(self.state,self.reference,self.state[5:11],
                                                 snapshot,10.,self.context)
        result,info = step(False)
        self.assertEqual(info['selection'],'obstruction_retreat')
        self.assertEqual(info['selected_family'],'retreat')
        self.assertTrue(info['base_obstruction_search']['retreat_valid'][0])
        self.assertLess(result[0][0,0],0.)
        self.assertAlmostEqual(result[0][0,1],0.)
        result,report = step(True)
        self.assertIsNone(result)
        self.assertFalse(any(report['retreat_valid']))

    def test_moving_track_checks_detours_before_the_duplicate_nominal_arm_batch(self):
        with patch.object(self.planner,'evaluate',wraps=self.planner.evaluate) as evaluate:
            result,info = self.step(100.,-.30,1.)
        self.assertIsNotNone(result)
        self.assertEqual(info['selection'],'obstruction_arc')
        self.assertEqual([len(call.args[1]) for call in evaluate.call_args_list],[8,1])
        # The optional second batch checks only the quicker version of the selected arc.

    def test_exhausted_retreat_does_not_spend_the_last_time_on_random_draws(self):
        planner = self.planner
        planner.random_samples = 4
        self.context['refinement_deadline'] = .124
        clock = [0.]
        def rejected(state,controls,*args,**kwargs):
            count = len(controls)
            clock[0] += .104
            planner.last_external_gaps = np.full(count,-.04)
            planner.last_evaluation_diagnostics = {}
            return np.ones(count),np.zeros(count,dtype=bool),planner.last_external_gaps,np.zeros((count,planner.H+1,17))
        with patch.object(planner,'obstruction_arcs',return_value=(None,{'retreat_valid':[False]*3})), \
                patch.object(planner,'evaluate',side_effect=rejected) as checked, \
                patch('active_arm_mppi.time.monotonic',side_effect=lambda:clock[0]):
            result,info = self.step(100.,-.3,1.)
        self.assertIsNone(result)
        self.assertEqual(info['search_budget_stop'],'before_random')
        self.assertEqual([len(call.args[1]) for call in checked.call_args_list],[6])

    def test_checked_brake_then_reverse_can_start_with_immediate_safe_deceleration(self):
        self.header[[3,18]] = 10.
        snapshot = Snapshot(self.header.copy(), np.ones((65,65,40)),
                            [(np.array([-.05,0.,0.]),self.tree)], True, (7,))
        def crossing(spheres,times):
            gap = .13-.09*(times-10.)-spheres[:,0,0]
            return gap,np.zeros_like(gap)
        snapshot.query = crossing
        self.context.update(base_obstruction=(.45,0.),local_track_id=7)
        self.state[3] = .095
        self.planner.last_published_base = (9.96,(.095,0.))
        result,info = self.planner.obstruction_arcs(self.state,self.reference,self.state[5:11],
                                                    snapshot,10.,self.context)
        self.assertIsNotNone(result)
        self.assertEqual(info['selection'],'obstruction_retreat')
        self.assertEqual(info['base_obstruction_search']['retreat_first_step'],'brake')
        np.testing.assert_allclose(result[0][0,:2],0.)
        self.assertLess(result[0][1,0],0.)

    def test_issued_slew_uses_elapsed_publication_time_and_preserves_braking(self):
        p, limits = self.planner, self.planner.limits
        p.last_published_base = (20.,(-.074,.35))
        self.state[3:5] = [-.08,.34]
        controls = np.zeros((2,p.H,8))
        controls[0,:,:2] = [.05,-.35]
        p.shape_detour_controls(controls,self.state,20.054,None)
        np.testing.assert_array_equal(controls[1],0.)
        sequence = np.vstack([p.last_published_base[1],controls[0,:,:2]])
        change = np.diff(sequence,axis=0)
        step = np.r_[.054,np.full(p.H-1,p.dt)]
        dv,dw = change.T
        self.assertTrue(np.all(abs(dv) <= limits['accel']*step+1.e-9))
        self.assertTrue(np.all(abs(dw) <= limits['angular_accel']*step+1.e-9))
        for side in (-1., 1.):
            self.assertTrue(np.all(abs(dv+side*.5*limits['track']*dw) <= limits['wheel_a']*step+1.e-9))


    def test_only_approved_arc_uses_higher_speed_at_strict_delivery(self):
        import test_mppi_execution_gate as gate
        from unittest.mock import Mock

        for selection, ranked_limit, latest, reject, expected in (
                ('obstruction_arc', .10, .10, False, (.15,.10)),
                ('obstruction_arc', .10, .10, True, (.15,.10)),
                ('obstruction_arc', .10, .08, False, (.08,0.)),
                ('obstruction_arc', None, .10, False, (.10,0.)),
                ('nominal', .10, .10, False, (.10,0.)),
                ('obstruction_arc', .10, .001, False, (0.,0.))):
            with self.subTest(selection=selection, ranked=ranked_limit, latest=latest, reject=reject):
                f = gate.ExecutionDeliveryTests(methodName='runTest')
                f.setUp()
                f.feed(gate.message(100.))
                n = f.node
                n.safety_speed_limit = latest
                n.limits.update(vmax=.25, wmax=.35)
                n.hold_obstacle_endpoint_in_preview = True
                n.snapshot = Snapshot(self.header.copy(), np.ones((2,2,2)), [])
                n.snapshot.header[[3,18]]=100.
                n.reference.native = type('Native',(),dict(start=99.))()
                n.reference.obstruction_at = Mock(return_value=np.array([.7,0.]))
                search = dict(hit_xy=[.7,0.], profile='arc')
                if ranked_limit is not None:
                    search['side_cruise_from_limit'] = ranked_limit
                command = np.array([[.15,.05,0.,0.,0.,0.,0.,0.]])
                n.reference.plan.return_value = ((command,f.predicted),dict(feasible=1,
                    mode='whole_body_fallback',source_stamp=99.,selected_family='left',selection=selection,base_obstruction_search=search))
                n.reference.plan.side_effect = None
                def check(kernel, state, actual, snap, now, *hit, **options):
                    self.assertIs(snap,n.snapshot)
                    self.assertFalse(snap.hold_obstacle_endpoint_in_preview)
                    self.assertAlmostEqual(actual[0],expected[0])
                    self.assertEqual(options.get('minimum_external_gap',0.),expected[1])
                    if latest <= .001:
                        self.assertEqual(actual[1],0.)
                    if reject:
                        raise ValueError('command_hold_or_braking_rejected_by_latest_state_or_map')
                    return f.checked
                with patch('whole_body_mppi.rospy.get_time',return_value=100.), \
                        patch('whole_body_mppi.checked_first_step',side_effect=check) as strict:
                    n.cycle()
                strict.assert_called_once()
                if reject:
                    f.assert_no_motion_delivery()
                else:
                    n.arm_pub.publish.assert_called_once()
                    self.assertAlmostEqual(n.base_pub.publish.call_args.args[0].linear.x,expected[0])

    def test_crossing_reserve_needs_observed_shift_and_a_checked_rear_path(self):
        from dataclasses import replace
        for shift, speed, rear_blocked, expected in (
                (0., .4, False, 'obstruction_arc'),
                (.09, -.4, False, 'obstruction_arc'),
                (.09, .4, False, 'obstruction_retreat'),
                (.09, .4, True, 'obstruction_yield')):
            with self.subTest(shift=shift, speed=speed, rear_blocked=rear_blocked):
                self.setUp()
                ctx,scene = self.matched_approach(.42,-.22,.20,.14)
                tree = scene.groups[0][1]
                evaluate = self.planner.evaluate
                def swept(state,controls,*args,**kwargs):
                    cost,valid,gap,path = evaluate(state,controls,*args,**kwargs)
                    if rear_blocked and len(controls)==1 and controls[0,0,0]<0.:
                        valid[0] = False
                    return cost,valid,gap,path
                with patch.object(self.planner,'evaluate',side_effect=swept):
                    for i,dy in enumerate((0.,shift)):
                        now = 100.+i*.15
                        scene.header[[3,18]] = now
                        obs = replace(scene, groups=[(np.array([0.,speed,0.]), cKDTree(tree.data+[0.,dy,0.]))])
                        ctx['base_obstruction'] = (.42,-.22+dy)
                        result,info = self.planner.obstruction_arcs(self.state,self.reference,
                            self.state[5:11],obs,now,ctx)
                        self.assertEqual(info['selection'],expected if i else 'obstruction_arc')
                        if expected=='obstruction_yield' and i:
                            np.testing.assert_array_equal(result[0][0,:2],0.)

    def test_track_outside_lane_can_cross_into_needed_turning_room(self):
        from dataclasses import replace
        ctx,scene = self.matched_approach(.42,-.57,.10,.14)
        points = scene.groups[0][1].data
        for i,dy in enumerate((0.,.09)):
            now = 100.+i*.15
            scene.header[[3,18]] = now
            ctx['base_obstruction'] = (.42,-.57+dy)
            observed = replace(scene,groups=[(np.array([0.,.4,0.]),cKDTree(points+[0.,dy,0.]))])
            _,info = self.planner.obstruction_arcs(self.state,self.reference,self.state[5:11],observed,now,ctx)
            search = info.get('base_obstruction_search',info)
            self.assertEqual(len(search['valid']),10)  # Both alongside templates exist.
            self.assertEqual(bool(search.get('measured_crossing_approach')),bool(i))
        self.assertEqual(info['selection'],'obstruction_retreat')

    def test_failed_faster_sweep_keeps_the_checked_cautious_controls(self):
        original = self.planner.evaluate
        batches = []
        def evaluate(state, controls, *args, **kwargs):
            cost,valid,gap,states = original(state,controls,*args,**kwargs)
            batches.append(controls.copy())
            if len(controls) == 1:
                # The original speed was roomy. The quicker path is safe but
                # lacks the two-cell reserve at an intermediate swept pose.
                self.planner.last_external_gaps[:] = .099
            return cost,valid,gap,states
        with patch.object(self.planner,'evaluate',side_effect=evaluate):
            result,info = self.step(100.,-.30,1.)
        self.assertEqual([len(b) for b in batches],[8,1])
        search = info['base_obstruction_search']
        self.assertNotIn('side_cruise_from_limit',search)
        self.assertNotIn('cruise_external_gap_m',search)
        np.testing.assert_array_equal(result[0],batches[0][search['arc_template']])


if __name__ == '__main__':
    unittest.main()

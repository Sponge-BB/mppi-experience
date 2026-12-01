"""Read-only native-reference handoff; no synthetic path or execution authority.

PolynomialTraj has neither a goal identifier nor an atomic bundle terminator.
Goal association uses original timestamps; a received prefix is usable only
after 30 ms quiet. This does not implement fast-to-slow prefix injection.
Base and arm use the original controller's validated virtual trajectory phase.
A progress scale change slows the reference clock, not the actuator. It is a
soft tracking update, not a trajectory revision or a safety-stop command. The
next cycle samples the updated phase; delivery still checks the actual command
against current feedback, collision prediction and explicit safety speed limits.
A reference is limited to its current gear block. Joint samples reaching that
block's end hold its endpoint until controller progress enters the next block.
"""
import threading
import time
import numpy as np
from scipy.spatial import cKDTree

from active_arm_mppi import WholeBodyMPPI
from native_reference import NativeReference, fingerprint, sampled_reference


class NativeReferenceAdapter:
    def __init__(self, standby_kernel, navigation_kernel=None, clock=None, resume_distance=.05,
                 yaw_hold_speed=.04, continue_observed_detour=False):
        self.standby = standby_kernel
        k = standby_kernel
        self.navigation = navigation_kernel if navigation_kernel is not None else WholeBodyMPPI(
            k.model, k.limits, (k.qmin, k.qmax, k.vmax, k.amax), k.postures,
            enabled=k.enabled, seed=k.seed, horizon=k.H, step=k.dt,
            random_samples=k.random_samples, arm_position_servo=k.arm_position_servo)
        self.native = NativeReference()
        self.lock = threading.RLock()
        self.plan_lock = threading.Lock()
        # ROS/sim time can advance differently from the wall-time solve budget.
        # The ROS node supplies its actual clock for source-age checks.
        self.clock = clock
        self.resume_distance = float(resume_distance)
        if not np.isfinite(self.resume_distance) or self.resume_distance < 0.:
            raise ValueError('invalid native base recovery distance')
        self.yaw_hold_speed = float(yaw_hold_speed)
        if not np.isfinite(self.yaw_hold_speed) or self.yaw_hold_speed < 0.:
            raise ValueError('invalid native yaw hold speed')
        self.active = False
        self.goal_stamp = self.goal_received = None
        self.goal_pose = None
        self.min_start = self.last_start = 0.
        self.scheduled_starts = set()
        self.arm_pieces = []
        self.revision = 0
        self.planned_revision = -1
        self.reason = 'standby_no_navigation_goal'
        self.progress = None
        self.pending = None
        self.progress_max_age = .25
        # ROS /clock and progress are separate transports; one 5 ms clock tick
        # can arrive after its progress message. Match the feedback skew budget.
        self.progress_clock_skew = .005 + 1e-8
        self.terminal_window = None
        self.continue_observed_detour = continue_observed_detour
        self.observed_hint_used = False
        self.observed_detour = None
        self.base_obstruction = None
        self.detour_reference_start = None
        self.base_speed_limit = None
        self.delivered_pass = None
        self.frozen_rejoin = None

    def feed_base_obstruction(self, msg, now):
        """A fresh occupied voxel on this particular native trajectory; never a speed command."""
        p = msg.point
        stamp = msg.header.stamp.to_sec()
        with self.lock:
            if (msg.header.frame_id != 'world' or not self.active or not self.native.refs
                    or not np.isfinite([p.x, p.y, p.z, stamp, now]).all()
                    or abs(abs(p.z)-self.native.start) > 1e-6 or stamp <= 0.
                    or not -.005 <= now-stamp <= .4):
                return
            prev = self.base_obstruction
            if (prev is not None and prev[0] == self.native.start
                    and (stamp < prev[1] or (stamp == prev[1] and p.z > 0))):
                return
            if p.z < 0.:
                self.observed_detour = None
            self.observed_hint_used = False
            self.base_obstruction = (self.native.start, stamp, (p.x, p.y) if p.z > 0 else None)
            if p.z < 0:
                self.detour_reference_start = None

    def obstruction_at(self, now):
        hint = self.base_obstruction
        if (hint is not None and hint[0] == self.native.start
                and -.005 <= now-hint[1] <= .4):
            return hint[2]
        return None

    def _measured_blocker(self, now, snapshot, state):
        """Associate one measured track with the occupied voxel and this remaining native gear."""
        if (self.pending is not None or snapshot is None or not snapshot.fresh(now)
                or snapshot.header[28] != 1 or snapshot.header[19] != 1 or not snapshot.track_ids
                or len(snapshot.track_ids) != len(snapshot.groups)):
            return None
        phase, _, error = self._phase(now)
        if error:
            return None
        block = int(np.searchsorted([t[-1] for t in self.native.times], phase))
        if block >= len(self.native.refs):
            return None
        hit = np.asarray(self.base_obstruction[2])
        times = self.native.times[block]
        remaining = self.native.refs[block][np.searchsorted(times, phase):]
        if not len(remaining):
            return None
        # Test against the actual base geometry at the nearest upcoming native
        # pose. A person beside the route, or behind the robot, cannot renew it.
        nearest = remaining[np.argmin(np.sum((remaining[:, :2]-hit)**2, axis=1))]
        yaw = nearest[2]
        if not np.isfinite(yaw):
            return None
        axis = np.array([np.cos(yaw), np.sin(yaw)])
        if self.native.gears[block] * ((hit-state[:2]) @ axis) <= 0.:
            return None
        normal = np.array([-axis[1], axis[0]])
        fixed = self.navigation.model.fixed_spheres
        resolution = snapshot.header[11]
        by_id = {}
        for track_id, (_, tree) in zip(snapshot.track_ids, snapshot.groups):
            if track_id <= 0 or int(track_id) != track_id:
                continue
            points = tree.data
            distance = np.linalg.norm(points[:, :2]-hit, axis=1)
            near = distance <= 3.*resolution
            if not near.any():
                continue
            xyz = points[near].copy()
            offset = xyz[:, :2]-nearest[:2]
            xyz[:, 0], xyz[:, 1] = offset @ axis, offset @ normal
            occupied = np.any(np.sum((xyz[:, None, :]-fixed[:, :3])**2, axis=2)
                              <= (fixed[:, 3]+resolution)**2, axis=1)
            if not occupied.any():
                continue
            indices = np.flatnonzero(near)[occupied]
            idx = indices[np.argmin(distance[indices])]
            candidate = (distance[idx], tuple(points[idx, :2]), (np.mean(points[:, :2],axis=0)-nearest[:2]) @ normal)
            if track_id not in by_id or candidate[0] < by_id[track_id][0]:
                by_id[track_id] = candidate
        if len(by_id) == 1:
            track_id, (_, xy, lateral) = next(iter(by_id.items()))
            return (self.revision, block, int(track_id)), xy, lateral
        return None

    def clearance_track_at(self, now, snapshot, state):
        """Only rank the initial side for a current direct hint with one matching tracked body."""
        if (not self.continue_observed_detour or self.observed_hint_used
                or self.obstruction_at(now) is None):
            return None
        measured = self._measured_blocker(now, snapshot, state)
        return measured[0][2] if measured is not None else None

    def route_track_at(self, now, snapshot, state, samples=None):
        """Find a measured track overlapping the remaining base route and its forecast margin.

        This only nominates a point for checked left/right proposals. It does
        not certify a rollout, override a speed limit, or advance native phase.
        """
        if (not self.continue_observed_detour or not self.active or not self.native.refs
                or (self.pending is not None and now >= self.pending['native'].start)
                or snapshot is None or not snapshot.track_ids or len(snapshot.track_ids) != len(snapshot.groups)
                or snapshot.header[28] != 1 or not snapshot.fresh(now)):
            return None
        if samples is None:
            phase, _, error = self._phase(now)
            if error or not self.native.refs:
                return None
            block = int(np.searchsorted([t[-1] for t in self.native.times], phase))
            if block >= len(self.native.refs):
                return None
            samples = self._base_samples(phase, 1., state[2], block)
        motion = samples[-1, :2] - samples[0, :2]
        travel = np.linalg.norm(motion)
        if travel < max(1e-6, self.resume_distance):
            return None
        h = snapshot.header
        age = np.clip(now-h[18] + self.navigation.dt*np.arange(len(samples)), 0., h[16])
        margin = h[11]+h[25]+h[26]*age+.5*h[27]*age**2
        fixed = self.navigation.model.fixed_spheres
        c, s = np.cos(samples[:, 2:3]), np.sin(samples[:, 2:3])
        points = np.empty((len(samples), len(fixed), 3))
        points[:, :, 0] = samples[:, 0:1] + c*fixed[:, 0]-s*fixed[:, 1]
        points[:, :, 1] = samples[:, 1:2] + s*fixed[:, 0]+c*fixed[:, 1]
        points[:, :, 2] = fixed[:, 2]
        best_gap, best = 0., None
        for track, (velocity, tree) in zip(snapshot.track_ids, snapshot.groups):
            if track <= 0 or int(track) != track:
                continue
            query = points-age[:, None, None]*velocity
            lower = np.maximum(np.maximum(tree.mins-query, query-tree.maxes), 0.)
            radius = fixed[:, 3]+margin[:, None]
            near = np.sum(lower*lower, axis=2) <= radius*radius
            if not np.any(near):
                continue
            # Choose the nearest eligible measured point. When the vehicle is
            # alongside a person, the nearest sample on their trailing face can
            # lie behind us while their leading face still occupies this route.
            ahead = (tree.data[:, :2]-state[:2]) @ motion > 0.
            if not np.any(ahead):
                continue
            forward_tree = tree if np.all(ahead) else cKDTree(tree.data[ahead])
            distance, index = forward_tree.query(query[near])
            gap = distance-radius[near]
            nearest = int(np.argmin(gap))
            if gap[nearest] <= best_gap:
                best_gap = gap[nearest]
                best = (int(track), tuple(forward_tree.data[index[nearest], :2]))
        return best

    def detour_hit(self, now, snapshot, state):
        """Revalidate a previously delivered arc from this scan, also at publication."""
        direct = self.obstruction_at(now)
        previous = self.observed_detour
        if previous is None:
            return direct
        source = snapshot.header[18] if snapshot is not None else 0.
        measured = self._measured_blocker(now, snapshot, state)
        if (measured is None or measured[0] != previous['identity']
                or not 0. <= source-previous['stamp'] <= snapshot.header[15]
                or measured[2]*previous['lateral_sign'] < -snapshot.header[11]):
            self.observed_detour = None
            return direct
        previous['stamp'] = source
        if not previous['lateral_sign'] and abs(measured[2]) > snapshot.header[11]:
            previous['lateral_sign'] = np.sign(measured[2])
        return direct if direct is not None else measured[1]

    def _pass_curve_key(self, block):
        return (self.goal_stamp, self.native.start, self.native.epoch, self.native.revision,
                block, self.native.gears[block])

    @staticmethod
    def _resampled_stationary_rejoin(old, new, cell):
        """Recognize denser sampling of a stationary 3-D footprint for an issued return."""
        if min(len(old.data), len(new.data)) < 12:
            return False
        edges = np.array([new.mins-old.mins, new.maxes-old.maxes])
        translation = np.maximum(0., edges.min(axis=0)) + np.minimum(0., edges.max(axis=0))
        if (np.max(np.abs(edges)) > .5*cell or np.linalg.norm(translation) > .2*cell
                or np.min(np.minimum(old.maxes-old.mins, new.maxes-new.mins)) < 2.*cell):
            return False
        coverage = [np.mean(np.isfinite(a.query(b.data, distance_upper_bound=cell)[0]))
                    for a, b in ((old, new), (new, old))]
        return min(coverage) >= .75 and max(coverage) >= .95

    def pass_guidance_at(self, now, snapshot, state, delivered_alongside=False):
        """Use the measured pose on the active gear after an actually delivered pass."""
        memo = self.delivered_pass
        if (memo is None or not self.active or self.pending is not None or snapshot is None
                or not snapshot.fresh(now) or snapshot.header[28] != 1 or snapshot.header[19] != 1):
            return None
        revision, block, track, side = memo['identity']
        phase, scale, error = self._phase(now)
        if error or block >= len(self.native.refs) or self._pass_curve_key(block) != memo['curve']:
            return None
        single = snapshot.track_ids == (track,) and len(snapshot.groups) == 1
        if len(snapshot.groups) != len(snapshot.track_ids) or (snapshot.track_ids and not single):
            self.delivered_pass = None
            return None
        if not single:
            memo.pop('rejoin',None)
        scan = snapshot.header[18]
        if revision != self.revision:
            # A rejected command remains rejected. Nominate a new pass only
            # after new progress and a newer, matching scan on the same curve.
            old_scan, old_tree, last_progress, last_xy = memo['observation']
            if (not single or self.progress[0] <= last_progress
                    or not 0. < scan-old_scan <= snapshot.header[15]
                    or np.linalg.norm(state[:2]-last_xy) > (self.navigation.limits['vmax']
                       *(scan-old_scan)+snapshot.header[11])):
                return None
            tree = snapshot.groups[0][1]
            issued = memo.get('rejoin')
            if not (snapshot._same_observed_surface(old_tree,tree,snapshot.header[11]) or
                    snapshot._same_visible_face(old_tree,tree,snapshot.header[11]) or
                    (issued is not None and scale == 0. and snapshot.confirmed_single_stationary_track(track)
                     and snapshot.stationary_since[track][0] <= issued[0] and self.goal_pose is not None
                     and block == len(self.native.refs)-1
                     and np.linalg.norm(self.native.refs[block][-1, :2]-self.goal_pose[:2]) < .01
                     and self._resampled_stationary_rejoin(old_tree, tree, snapshot.header[11]))):
                self.delivered_pass = None
                return None
        times = self.native.times[block]
        if block != np.searchsorted([t[-1] for t in self.native.times],phase) or phase >= times[-1]:
            return None
        path, arc = self.native.refs[block], memo['arc']
        lo = max(memo['start'], np.searchsorted(times,phase))
        hi = memo['end']
        if lo >= hi:
            return None
        distances = np.linalg.norm(path[lo:hi+1,:2]-state[:2],axis=1)
        nearest = lo+np.argmin(distances)
        if revision != self.revision:
            # A looping route may pass the same place at two different phases.
            close = np.flatnonzero(distances <= distances[nearest-lo]+snapshot.header[11])
            if np.any(np.diff(close) > 1):
                return None
        look = min(hi,np.searchsorted(arc,arc[nearest]+.45))
        before = max(lo,np.searchsorted(arc,arc[nearest]-.12))
        direction = path[look,:2]-path[before,:2]
        if np.linalg.norm(direction) < 1e-6:
            return None
        axis = direction/np.linalg.norm(direction)
        resolution = snapshot.header[11]
        travelled = state[:2]-memo['entry']
        if travelled@axis < max(2.*resolution,self.resume_distance):
            return None
        sensed = [tree.data[:,:2] for ident,(_,tree) in zip(snapshot.track_ids,snapshot.groups)
                  if ident == track]
        direct = self.obstruction_at(now)
        if direct is not None and (not sensed or
                np.min(np.linalg.norm(np.vstack(sensed)-direct,axis=1)) > 3.*resolution):
            return None
        stage = 'rejoin'
        parallel_target = None
        continued_rejoin = False
        target = path[look,:2].copy()
        if sensed:
            # The native curve may already bend back towards the person while
            # the rear is still passing. Use the direction actually travelled
            # since a checked alongside command, with the current track and
            # whole-body footprint. A new gear/route/track invalidates the memo.
            corridor = travelled/np.linalg.norm(travelled)
            normal = np.array([-corridor[1],corridor[0]])
            body = self.navigation.spheres(state[None])[0]
            relative = body[:,:2]-state[:2]
            along, across = relative@corridor, relative@normal
            rear, front = np.min(along-body[:,3]),np.max(along+body[:,3])
            xy = np.vstack(sensed)-state[:2]
            obstacle = xy@corridor
            if obstacle.min() > front+resolution:
                return None
            rear_separation = rear-obstacle.max()
            lateral = xy@normal
            gap = (np.min(across-body[:,3])-lateral.max() if side == 'left'
                   else lateral.min()-np.max(across+body[:,3]))
            issued = memo.get('rejoin')
            if (issued is not None or delivered_alongside) and rear_separation > 0.:
                # A side gap must cover the full forecast uncertainty.
                horizon = snapshot.header[16]
                required = (2.*resolution + snapshot.header[25] + snapshot.header[26]*horizon
                            + .5*snapshot.header[27]*horizon**2)
                stationary = snapshot.confirmed_single_stationary_track(track)
                stationary_clear = gap >= required and stationary
                if delivered_alongside:
                    # A just-published parallel action can confirm the old measured
                    # entrance across a feedback interruption at the rear boundary.
                    # It never certifies a turn or inherits an old rejoin target.
                    if (revision != self.revision and scale == 0. and stationary_clear
                            and snapshot.stationary_since[track][0] <= old_scan
                            and rear_separation <= resolution+self.navigation.limits['vmax']*(scan-old_scan)):
                        memo['identity'] = (self.revision, block, track, side)
                        memo['observation'] = (scan, snapshot.groups[0][1], self.progress[0], state[:2].copy())
                    return None
                age = scan-issued[0]
                if (revision != self.revision and stationary and not stationary_clear
                        and rear_separation > resolution and gap > resolution):
                    # A diagonally trailing person can be distant from every
                    # body sphere even if the lateral projection is small.
                    distance, _ = cKDTree(tree.data[:, :2]).query(body[:, :2])
                    stationary_clear = np.all(distance - body[:, 3] >= required)
                continued_rejoin = (0. <= age <= snapshot.header[15] and stationary_clear
                    and snapshot.stationary_since[track][0] <= issued[0]
                    and np.linalg.norm(target-issued[1]) <= 2.*resolution+self.navigation.limits['vmax']*age)
            if delivered_alongside:
                return None
            if rear_separation <= resolution and not continued_rejoin:
                if gap <= resolution:
                    return None
                stage = 'pass_tail'
                axis = corridor
                remaining = (path[hi,:2]-state[:2])@axis
                ahead = min(arc[look]-arc[nearest], remaining)
                target = state[:2].copy()
                if ahead > self.resume_distance:
                    target += ahead*axis
                    # The measured tail has not passed yet. Turn back towards
                    # the active route only within available lateral reserve.
                    # The nominated target still undergoes the full moving-body
                    # and braking-tail evaluation on this snapshot.
                    toward_track = normal*(-1. if side == 'left' else 1.)
                    requested = max(0.,(path[look,:2]-target) @ toward_track)
                    horizon = snapshot.header[16]
                    reserve = (2.*resolution+snapshot.header[25]+snapshot.header[26]*horizon
                               +.5*snapshot.header[27]*horizon**2)
                    if requested > 0. and gap > reserve:
                        path_xy = np.linspace(state[:2],target,1+int(np.ceil(ahead/resolution)))
                        poses = np.column_stack((path_xy,np.full(len(path_xy),state[2])))
                        outer_gap = self.navigation.outward_map_clearance(
                            poses[None],-toward_track[None],snapshot)[0]
                        fixed = self.navigation.model.fixed_spheres
                        radius = np.max(np.linalg.norm(fixed[:,:2],axis=1)+fixed[:,3])
                        correction = min(requested,gap-reserve,.5*ahead,max(0.,radius-outer_gap))
                        if correction > 1e-6:
                            parallel_target = target.tolist()
                            target += correction*toward_track
        # A disappeared or passed track restores normal native rejoin immediately.
        if (scale > 0. and stage == 'rejoin'
                and np.linalg.norm(state[:2]-path[lo,:2]) <= self.resume_distance):
            self.delivered_pass = None
            return None
        if revision != self.revision:
            if stage != 'pass_tail' and not continued_rejoin:
                return None
            memo['identity'] = (self.revision, block, track, side)
        if stage == 'pass_tail' and single and scan >= memo['observation'][0]:
            memo['observation'] = (scan, snapshot.groups[0][1], self.progress[0], state[:2].copy())
        heading = np.arctan2(self.native.gears[block]*axis[1],self.native.gears[block]*axis[0])
        guidance = dict(stage=stage, track_id=track, target=target.tolist(), yaw=float(heading),
                    remaining=float(np.linalg.norm(state[:2]-target)),
                    speed=float(min(self.navigation.limits['vmax'],
                                    np.max(abs(path[memo['start']:hi+1,3])))),
                    gear=self.native.gears[block], side=side)
        if parallel_target is not None:
            guidance['parallel_target'] = parallel_target
        return guidance

    def mark_pass_stage_delivered(self, now, snapshot, state, guidance):
        memo = self.delivered_pass
        if memo is None:
            return
        revision, _, track, side = memo['identity']
        if (guidance['stage'] == 'rejoin' and guidance['track_id'] == track
                and guidance['side'] == side and revision == self.revision
                and self.progress is not None and self.pending is None and snapshot.fresh(now)
                and snapshot.confirmed_single_stationary_track(track)):
            phase, scale, error = self._phase(now)
            if error is None and scale == 0.:
                # This records a published return only to prevent later reversal.
                # It never certifies another maneuver or advances the native clock.
                self.frozen_rejoin = (memo['curve'], phase)
            memo['rejoin'] = (snapshot.header[18], np.asarray(guidance['target']))
            memo['observation'] = (snapshot.header[18], snapshot.groups[0][1], self.progress[0],
                                   state[:2].copy())
        else:
            memo.pop('rejoin',None)

    def mark_detour_delivered(self, now, snapshot, state, family, passed_track=None):
        if self.delivered_pass is not None:
            self.delivered_pass.pop('rejoin',None)
        self.detour_reference_start = self.native.start
        if (passed_track is not None and self.continue_observed_detour and snapshot.fresh(now)
                and snapshot.header[28] == 1 and snapshot.header[19] == 1
                and family in ('left', 'right') and snapshot.track_ids == (passed_track,)
                and len(snapshot.groups) == 1):
            phase, _, error = self._phase(now)
            if not error and self.pending is None:
                block = int(np.searchsorted([t[-1] for t in self.native.times], phase))
                identity = (self.revision, block, passed_track, family)
                memo = self.delivered_pass
                if (memo is not None and memo['identity'][0] != self.revision
                        and memo['identity'][1:] == identity[1:]):
                    self.pass_guidance_at(now,snapshot,state,delivered_alongside=True)
                if block < len(self.native.refs) and (self.delivered_pass is None
                        or self.delivered_pass['identity'] != identity):
                    path = self.native.refs[block]
                    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1))]
                    start = min(np.searchsorted(self.native.times[block],phase),len(path)-1)
                    reach = np.max(np.linalg.norm(self.navigation.model.fixed_spheres[:,:2],axis=1)
                                   + self.navigation.model.fixed_spheres[:,3])
                    # Bound the projected search to this local bypass. Do not
                    # jump to a distant crossing of a looping native path.
                    span = self.navigation.H*self.navigation.dt*self.navigation.limits['vmax']
                    self.delivered_pass = dict(identity=identity, curve=self._pass_curve_key(block),
                        progress=self.progress[:2], observation=(snapshot.header[18],snapshot.groups[0][1],
                                                               self.progress[0],state[:2].copy()),
                        entry=state[:2].copy(), start=start,arc=arc,end=min(len(path)-1,np.searchsorted(
                            arc,arc[start]+2.*span+3.*reach+np.linalg.norm(path[start,:2]-state[:2]))))
        if self.observed_detour is not None:
            self.observed_hint_used = True
            self.observed_detour['side'] = 1. if family == 'left' else -1.
            return
        if self.observed_hint_used or self.obstruction_at(now) is None:
            return
        measured = self._measured_blocker(now, snapshot, state)
        if measured is not None:
            self.observed_hint_used = True
            identity, _, lateral = measured
            self.observed_detour = dict(identity=identity, stamp=snapshot.header[18],
                lateral_sign=np.sign(lateral) if abs(lateral)>snapshot.header[11] else 0.,
                side=1. if family == 'left' else -1.)

    def forward_capture_targets(self, state, block, phase, scale, sample):
        """Spatial base targets only. None keeps timed tracking; an empty list means wait."""
        if scale != 0.:
            return None
        gear = self.native.gears[block]
        path = self.native.refs[block]
        start = np.searchsorted(self.native.times[block], phase, side='right')
        xy = np.vstack((sample[:2], path[start:, :2]))
        delta = np.diff(xy, axis=0)
        length = np.linalg.norm(delta, axis=1)
        keep = length > 1e-8
        if not np.any(keep):
            return None
        origins, tangent, length = xy[:-1][keep], delta[keep]/length[keep, None], length[keep]
        if (state[:2]-sample[:2]) @ tangent[0] <= self.resume_distance or not self.past_base_footprint(
                state, tangent[0], sample[:2]):
            return None
        # Project onto the first local approach along THIS gear, starting at
        # the frozen phase. A later lap at a self-intersection is not a shortcut.
        along = np.clip(np.sum((state[:2]-origins)*tangent, axis=1), 0., length)
        projected = origins + along[:, None]*tangent
        distances = np.linalg.norm(projected-state[:2], axis=1)
        rising = np.flatnonzero(np.diff(distances) > 1e-8)
        i = int(rising[0]) if len(rising) else int(np.argmin(distances))
        arc = np.r_[0., np.cumsum(length)]
        station = arc[i]+along[i]
        if station <= self.resume_distance:
            return None
        # More lateral displacement needs a longer lead. Never extrapolate at
        # the gear boundary. The parallel option keeps today's lateral offset.
        look = min(station+max(.45, distances[i]), arc[-1])
        j = min(np.searchsorted(arc, look, side='right')-1, len(length)-1)
        on_route = origins[j]+(look-arc[j])*tangent[j]
        parallel = state[:2]+on_route-projected[i]
        travel = gear*np.array([np.cos(state[2]), np.sin(state[2])])
        lead = (on_route-state[:2]) @ tangent[i]
        at_end = look == arc[-1]
        if at_end and np.linalg.norm(on_route-state[:2]) <= self.resume_distance:
            return [on_route]
        if lead <= 0. or look <= station:
            return []
        targets = []
        for fraction in (1., .5, 0.):
            target = parallel + fraction*(on_route-parallel)
            step = target-state[:2]
            # Near the block end a route-relative angle can steepen even
            # while the vehicle already points along a gentle approach to it.
            aligned_end = at_end and fraction == 1. and step @ travel >= .5*np.linalg.norm(step)
            if (step @ travel > self.resume_distance and (aligned_end or step @ tangent[i] >= .5*np.linalg.norm(step))
                    and not any(np.linalg.norm(target-old) < 1e-6 for old in targets)):
                targets.append(target)
        return targets

    def frozen_reference_behind(self, state, block, phase, scale, sample):
        if (self.frozen_rejoin is None or scale != 0. or self.pending is not None
                or self.frozen_rejoin != (self._pass_curve_key(block), phase)):
            return False
        # Compare along the gear's direction of travel, including reverse gear.
        # Require the frozen point to be behind the complete base footprint.
        axis = self.native.gears[block]*np.array([np.cos(sample[2]), np.sin(sample[2])])
        return self.past_base_footprint(state, axis, sample[:2])

    def past_base_footprint(self, state, axis, point):
        body = self.navigation.model.fixed_spheres
        yaw = state[2]
        forward = np.array([np.cos(yaw), np.sin(yaw)])
        left = np.array([-forward[1], forward[0]])
        rear = np.min(body[:,0]*(forward@axis) + body[:,1]*(left@axis) - body[:,3])
        return (state[:2]-point)@axis + rear > self.resume_distance

    def _clear(self, reason):
        self.frozen_rejoin = None
        self.delivered_pass = None
        self.observed_detour = None
        self.base_obstruction = None
        self.detour_reference_start = None
        self.native.clear()
        self.arm_pieces = []
        self.progress = None
        self.pending = None
        self.terminal_window = None
        self.standby.previous = self.navigation.previous = None
        self.reason = reason
        self.revision += 1

    def feed_goal(self, msg, now):
        with self.lock:
            try:
                stamp = float(msg.header.stamp.to_sec())
                p, q = msg.pose.position, msg.pose.orientation
                values = [now, stamp, p.x, p.y, p.z, q.x, q.y, q.z, q.w]
                if (not np.isfinite(values).all() or stamp <= 0 or stamp > now+.05 or
                        msg.header.frame_id != 'world' or
                        abs(np.linalg.norm([q.x, q.y, q.z, q.w])-1.) > .01):
                    raise ValueError('invalid_goal')
                if self.goal_stamp is not None and stamp <= self.goal_stamp:
                    return 'stale_goal'
            except (AttributeError, TypeError, ValueError, OverflowError):
                self.active = True
                self.goal_stamp = self.goal_received = None
                self.goal_pose = None
                self._clear('invalid_goal')
                return 'invalid'
            self.active = True
            self.goal_stamp, self.goal_received = stamp, float(now)
            norm_sq = q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w
            yaw = np.arctan2(2.*(q.w*q.z+q.x*q.y), norm_sq-2.*(q.y*q.y+q.z*q.z))
            self.goal_pose = np.array([p.x, p.y, yaw])
            self.min_start, self.last_start = max(stamp, now), 0.
            self._clear('waiting_native_reference_after_goal')
            return 'accepted'

    def finish(self):
        """Return to measured-pose standby after the planner reports arrival."""
        with self.lock:
            self.active = False
            self.goal_stamp = self.goal_received = None
            self.goal_pose = None
            self.min_start = self.last_start = 0.
            self._clear('standby_after_finish')

    def feed_progress(self, msg, now):
        """Consume mm_controller's {start, virtual seconds, time scale}."""
        with self.lock:
            if not self.active or not (self.native.refs or self.pending is not None):
                return 'ignored_without_native_reference'
            pending = None
            try:
                stamp = float(msg.header.stamp.to_sec())
                start, phase, scale = (float(msg.vector.x), float(msg.vector.y), float(msg.vector.z))
                if not np.isfinite([now, stamp, start, phase, scale]).all():
                    raise ValueError('invalid_native_progress')
                if self.pending is not None and abs(start-self.pending['native'].start) <= 1e-6:
                    pending = self.pending
                elif abs(start-self.native.start) > 1e-6 or not self.native.refs:
                    return 'stale_progress'
                previous = pending['progress'] if pending is not None else self.progress
                if previous is not None and stamp <= previous[0]:
                    return 'stale_progress'
                if phase < 0. or phase > 300. or not 0. <= scale <= 1.:
                    raise ValueError('invalid_native_progress')
                if previous is not None and phase+1e-6 < previous[1]:
                    raise ValueError('native_progress_reversed')
                if not -self.progress_clock_skew <= now-stamp <= self.progress_max_age:
                    raise ValueError('native_progress_stale')
            except (AttributeError, TypeError, ValueError, OverflowError) as exc:
                if pending is not None:
                    pending['progress'] = None
                    pending['reason'] = str(exc)
                else:
                    memo = self.delivered_pass
                    if (str(exc) != 'native_progress_stale' or (memo is not None
                            and phase+1e-6 < memo['progress'][1])):
                        self.delivered_pass = None
                    self.progress = None
                    self.reason = str(exc)
                    self.revision += 1
                return 'invalid'
            # Ordinary progress arrives at 100 Hz; it is not a new trajectory.
            # Revisions invalidate plans only on goal/trajectory changes/errors.
            if pending is not None:
                pending['progress'] = (stamp, phase, scale)
                pending['reason'] = 'waiting_native_progress'
                self._activate_pending(now)
            else:
                memo = self.delivered_pass
                if memo is not None:
                    prev_stamp, prev_phase = memo['progress']
                    elapsed = stamp-prev_stamp
                    advance = phase-prev_phase
                    if (not 0. <= elapsed <= self.progress_max_age or advance < -1e-6
                            or advance > elapsed+self.progress_clock_skew):
                        self.delivered_pass = None
                    else:
                        memo['progress'] = (stamp, phase)
                self.progress = (stamp, phase, scale)
            return 'accepted'

    def _pending_phase_error(self, now):
        progress = self.pending['progress']
        if progress is None:
            return self.pending['reason']
        if not -self.progress_clock_skew <= now-progress[0] <= self.progress_max_age:
            return 'native_progress_stale'
        return None

    def _activate_pending(self, now):
        """Swap base, joints and progress as one reference at its activation."""
        pending = self.pending
        if (pending is None or now < pending['native'].start or
                now-pending['native'].changed < .03 or self._pending_phase_error(now) is not None):
            return False
        self.observed_detour = None
        self.detour_reference_start = None
        self.native, self.arm_pieces, self.progress = (
            pending['native'], pending['arm_pieces'], pending['progress'])
        self.pending = None
        self.standby.previous = self.navigation.previous = None
        self.terminal_window = None
        self.reason = 'native_reference_ready'
        self.revision += 1
        return True

    def _phase(self, now):
        if self.progress is None:
            reason = (self.reason if self.reason in ('invalid_native_progress',
                      'native_progress_stale', 'native_progress_reversed') else 'waiting_native_progress')
            return None, None, reason
        stamp, phase, scale = self.progress
        if not -self.progress_clock_skew <= now-stamp <= self.progress_max_age:
            # mm_controller changes to the future start immediately. Preserve
            # the old phase only until that activation, backed by fresh progress
            # from the pending reference; never apply its phase to the old curve.
            bridge = (now >= stamp and self.pending is not None and
                      now < self.pending['native'].start and
                      self._pending_phase_error(now) is None)
            if not bridge:
                return None, None, 'native_progress_stale'
        # Back-project the bounded clock skew rather than advance a future phase.
        return max(0., phase+scale*(now-stamp)), scale, None

    def _base_reference(self, phase, scale, yaw):
        # Spatial preview for display/status only. Execution and scoring use
        # the exact timed samples below, never this resampled remaining path.
        ends = np.asarray([t[-1] for t in self.native.times])
        # Native SingulTrajData advances blocks only when t > duration.
        block = int(np.searchsorted(ends, phase, side='left'))
        times = self.native.times[block]
        path = sampled_reference([self.native.refs[block]], yaw)
        # Adjacent polynomial pieces both contain their common endpoint.
        unique = np.r_[np.diff(times) > 1e-12, True]
        times, path = times[unique], path[unique]
        current = np.array([np.interp(phase, times, path[:, i]) for i in (0, 1, 3)])
        angle = np.interp(phase, times, np.unwrap(path[:, 2]))
        current = np.array([current[0], current[1], (angle+np.pi) % (2*np.pi)-np.pi,
                            current[2]])
        if scale == 0.:
            # Paused means hold the current reference pose, not follow the
            # remaining spatial curve (whose guide has a minimum speed).
            path = np.repeat(current[None], 2, axis=0)
        else:
            path = np.vstack((current, path[times > phase+1e-12]))
        path[:, 3] *= scale
        return path, block, float(ends[block])

    def _arm_samples(self, relative_times):
        ends = np.cumsum([p[0] for p in self.arm_pieces])
        times = np.clip(np.asarray(relative_times), 0., ends[-1])
        # At an exact block boundary, retain the ending piece rather than
        # borrowing the next gear's first joint sample for endpoint holding.
        indices = np.minimum(np.searchsorted(ends, times, side='left'), len(ends)-1)
        local = times-np.r_[0., ends[:-1]][indices]
        coefficients = np.asarray([p[1] for p in self.arm_pieces])[indices]
        q = np.zeros((len(times), 6))
        for power in range(8):
            q = q*local[:, None]+coefficients[:, :, power]
        if not np.isfinite(q).all():
            raise ValueError('nonfinite_native_arm_samples')
        return q

    def _base_samples(self, phase, scale, yaw, block):
        """Exact same-phase base pose/feedforward for every rollout step.

        Columns are x, y, yaw, signed speed, angular speed, unscaled speed.
        Curvature and yaw use the original derivative, so clock slowdown never
        changes the heading target. Beyond this gear block, hold its endpoint;
        only the native clock can authorize the following block.
        """
        pieces = self.native.polynomials[block]
        ends = np.cumsum([p[0] for p in pieces])
        start = 0. if block == 0 else self.native.times[block-1][-1]
        phases = phase + scale*self.navigation.dt*np.arange(self.navigation.H+1)
        local_phases = np.clip(phases-start, 0., ends[-1])
        indices = np.minimum(np.searchsorted(ends, local_phases, side='left'), len(ends)-1)
        local = local_phases-np.r_[0., ends[:-1]][indices]
        coefficients = np.asarray([p[1] for p in pieces])[indices]
        p = np.zeros((len(local), 2)); v = p.copy(); a = p.copy()
        for power in range(8):
            p = p*local[:, None]+coefficients[:, :, power]
            if power < 7:
                v = v*local[:, None]+(7-power)*coefficients[:, :, power]
            if power < 6:
                a = a*local[:, None]+(7-power)*(6-power)*coefficients[:, :, power]
        speed = np.linalg.norm(v, axis=1)
        defined = speed > self.yaw_hold_speed
        gear = self.native.gears[block]
        heading = np.where(defined, np.arctan2(gear*v[:, 1], gear*v[:, 0]), yaw)
        omega = np.zeros(len(local))
        omega[defined] = scale*(v[defined, 0]*a[defined, 1]-v[defined, 1]*a[defined, 0])/speed[defined]**2
        signed_speed = gear*scale*speed
        at_end = phases >= start+ends[-1]
        signed_speed[at_end] = 0.; omega[at_end] = 0.
        samples = np.c_[p, heading, signed_speed, omega, speed]
        if not np.isfinite(samples).all():
            raise ValueError('nonfinite_native_base_samples')
        return samples

    def feed_trajectory(self, msg, now):
        with self.lock:
            if not self.active or self.goal_stamp is None:
                return 'ignored_without_valid_goal'
            if msg.action in (3, 4):
                return 'notice'
            if msg.action in (2, 5):
                self.min_start = max(self.min_start, now)
                # A recovery published after the abort can start earlier than
                # the cancelled future splice. Sort replacements afresh, while
                # keeping the identities of scheduled trajectories still in range.
                self.last_start = 0.
                self.scheduled_starts = {s for s in self.scheduled_starts if s >= self.min_start}
                self._clear('native_reference_cancelled')
                return 'cancel'
            try:
                stamp = float(msg.header.stamp.to_sec())
                if (not np.isfinite(now) or now < self.goal_received or
                        stamp < self.min_start or
                        (msg.trajectory_id == 1 and
                         (stamp <= self.last_start or stamp in self.scheduled_starts))):
                    return 'stale_reference'
                future = msg.trajectory_id == 1 and stamp > now
                if future:
                    target = dict(native=NativeReference(), arm_pieces=[], progress=None,
                                  reason='waiting_native_progress')
                elif (msg.trajectory_id != 1 and self.pending is not None and
                      abs(stamp-self.pending['native'].start) <= 1e-6):
                    target = self.pending
                else:
                    target = None
                    if msg.trajectory_id != 1 and stamp != self.native.start:
                        return 'stale_reference'
                native = self.native if target is None else target['native']
                result = native.feed(msg, now)
                if result == 'invalid':
                    raise ValueError(native.error)
                pieces = [(p.duration, np.asarray(p.data).reshape((8, 8), order='F')[2:].copy())
                          for p in msg.trajectory]
                if native.times[-1][-1] > 300.:
                    raise ValueError('native_prefix_exceeds_budget')
                if msg.trajectory_id == 1 and stamp >= now:
                    # Progress and appended blocks identify a curve by start
                    # stamp. Never revive a previously scheduled curve on replay.
                    self.scheduled_starts = {s for s in self.scheduled_starts if s >= now}
                    self.scheduled_starts.add(stamp)
                self.delivered_pass = None
                if target is not None:
                    target['arm_pieces'].extend(pieces)
                    if len(target['arm_pieces']) > 1000:
                        raise ValueError('native_prefix_exceeds_budget')
                    self.observed_detour = None
                    self.pending = target
                    self.last_start = max(self.last_start, native.start)
                    self.terminal_window = None
                    # Receiving future pieces does not invalidate an otherwise
                    # executable old reference. Activation has its own revision.
                    self._activate_pending(now)
                    return result
                self.observed_detour = None
                if result == 'replace':
                    self.detour_reference_start = None
                    self.arm_pieces = []
                    self.progress = None
                    self.pending = None
                    self.standby.previous = self.navigation.previous = None
                self.arm_pieces.extend(pieces)
                if self.native.times[-1][-1] > 300. or len(self.arm_pieces) > 1000:
                    raise ValueError('native_prefix_exceeds_budget')
                self.last_start = self.native.start
                self.terminal_window = None
            except (AttributeError, TypeError, ValueError, OverflowError) as exc:
                self._clear(str(exc))
                return 'invalid'
            self.revision += 1
            self.reason = 'native_reference_quiet_interval'
            return result

    def _reference(self, yaw, now, current_local_detour=False):
        self._activate_pending(now)
        reason = self.reason
        path = None
        pending_due = self.pending is not None and now >= self.pending['native'].start
        if pending_due:
            reason = ('native_reference_quiet_interval' if now-self.pending['native'].changed < .03
                      else self._pending_phase_error(now))
        elif self.native.refs:
            phase, scale, progress_error = self._phase(now)
            if now < self.native.start:
                reason = 'native_reference_not_started'
            elif now-self.native.changed < .03:
                reason = 'native_reference_quiet_interval'
            elif progress_error is not None:
                reason = progress_error
            # Match mm_controller's completion tolerance: its progress can
            # stop just below the exact endpoint when it switches to STAY.
            elif phase >= self.native.times[-1][-1]-1e-6:
                reason = 'native_reference_expired'
            elif (self.pending is not None and self.detour_reference_start == self.native.start
                  and self.obstruction_at(now) is None and not current_local_detour):
                # The base has turned off this curve. While its replacement is
                # pending, a missing occupancy update cannot authorize a turn
                # back to it. Only a currently measured bypass may continue here.
                reason = 'waiting_detour_handoff'
            else:
                path, block, block_end = self._base_reference(phase, scale, yaw)
                reason = 'native_reference_ready'
        elif self.pending is not None:
            reason = 'native_reference_not_started'
        diagnostics = dict(reference_source='native_polynomial' if self.active else 'standby',
            reference_status=reason, source_stamp=self.native.start if self.native.refs else None,
            goal_stamp=self.goal_stamp, goal_received_stamp=self.goal_received,
            message_hashes=list(self.native.messages), reference_hash=None,
            native_prefix_atomic=False, native_prefix_segments=self.native.last_id,
            fast_to_slow_prefix_enabled=False, native_arm_reference=None,
            native_phase=None, native_time_scale=None, native_gear_block=None,
            reference_revision=self.revision,
            pending_start_stamp=self.pending['native'].start if self.pending is not None else None)
        if path is not None:
            entire_path = sampled_reference(self.native.refs, yaw)
            diagnostics['reference_hash'] = fingerprint(np.column_stack((
                np.concatenate(self.native.times), entire_path,
                self._arm_samples(np.concatenate(self.native.times)))))
            times = np.minimum(block_end, phase+scale*self.navigation.dt*np.arange(1, self.navigation.H+1))
            diagnostics['native_arm_reference'] = self._arm_samples(times).tolist()
            diagnostics['native_arm_sample_phases'] = times.tolist()
            diagnostics['native_phase'] = phase
            diagnostics['native_time_scale'] = scale
            diagnostics['native_progress_stamp'] = self.progress[0]
            diagnostics['native_phase_source'] = ('handoff_bridge' if now-self.progress[0] > self.progress_max_age
                                                  else 'native_progress')
            diagnostics['native_gear_block'] = block
            diagnostics['native_gear'] = self.native.gears[block]
            diagnostics['native_base_reference_mode'] = 'timed_native_pose'
            diagnostics['native_base_resume_distance'] = self.resume_distance
            diagnostics['native_base_samples'] = self._base_samples(phase, scale, yaw, block).tolist()
            diagnostics['native_yaw_hold_speed'] = self.yaw_hold_speed
            diagnostics['native_block_end_phase'] = block_end
            diagnostics['native_arm_tail_policy'] = 'hold_current_gear_block_endpoint'
        return path, diagnostics

    def snapshot_path(self, yaw, now):
        """Return a fresh owned N x 4 sampled path, or None; never restamp it."""
        with self.lock:
            return self._reference(yaw, now)[0]

    def status(self, now, yaw=0., *, current_local_detour=False):
        with self.lock:
            return self._reference(yaw, now, current_local_detour)[1]

    def final_gear_goal_at(self, now, state):
        """Bound a geometric return to the true goal on the current frozen gear."""
        if (not self.continue_observed_detour or not self.active or self.pending is not None
                or self.goal_pose is None or not self.native.refs):
            return None
        phase, scale, error = self._phase(now)
        if error or scale != 0. or now < self.native.start:
            return None
        block = len(self.native.refs)-1
        times = self.native.times[block]
        if phase >= times[-1]-1e-6 or (block and phase <= self.native.times[block-1][-1]):
            return None
        path = self.native.refs[block][:,:2]
        target = path[-1]
        if np.linalg.norm(target-self.goal_pose[:2]) >= .01:
            return None
        # Exclude a short crossing of a long remaining curve or a waypoint
        # belonging to another gear. Limit both native and measured distance.
        k = self.navigation
        limit = k.limits['vmax'] if self.base_speed_limit is None else self.base_speed_limit
        reach = k.H*k.dt*min(limit,k.limits['vmax'])+self.resume_distance
        next_sample = max(0,np.searchsorted(times,phase)-1)
        if np.linalg.norm(np.diff(path[next_sample:],axis=0),axis=1).sum() > reach:
            return None
        delta = target-state[:2]
        distance = np.linalg.norm(delta)
        axis = target-path[0]
        if (not self.resume_distance < distance <= reach or np.linalg.norm(axis) <= self.resume_distance
                or (state[:2]-path[0])@axis <= self.resume_distance*np.linalg.norm(axis)):
            return None
        heading = self.native.gears[block]*np.array([np.cos(state[2]),np.sin(state[2])])
        if heading@delta < .95*distance:
            return None
        return target.copy()

    def terminal_pose_command(self, state, now, config):
        """Bounded yaw/joint settling at this goal's expired endpoint.

        The caller still owns current-state/map, stopping-envelope and execution
        checks. This does not renew the expired path or mark the goal finished.
        """
        with self.lock:
            state = np.asarray(state, dtype=float)
            if (not self.active or self.goal_stamp is None or self.goal_pose is None
                    or self.pending is not None or not self.native.refs or not self.arm_pieces
                    or state.shape != (17,) or not np.isfinite(state).all()
                    or now < self.native.start or now-self.native.changed < .03):
                return None
            phase, _, error = self._phase(now)
            end = self.native.times[-1][-1]
            if error is not None or phase < end-1e-6:
                return None
            # Segment identity is stricter than the measured arrival tolerance:
            # a local repair ending near the goal must not claim final alignment.
            if np.linalg.norm(self.native.refs[-1][-1, :2]-self.goal_pose[:2]) >= .01:
                return None
            arm_end = self._arm_samples(np.array([end]))[0]
            if (np.linalg.norm(state[:2]-self.goal_pose[:2]) > config['position_tolerance']
                    or np.max(np.abs(state[5:11]-arm_end)) > max(.30, config['arm_tolerance'])):
                return None
            identity = (self.goal_stamp, self.native.start, self.native.epoch, self.native.last_id)
            if self.terminal_window is None or self.terminal_window[0] != identity:
                self.terminal_window = (identity, now)
            elapsed = now-self.terminal_window[1]
            if elapsed < 0. or elapsed >= config['timeout']:
                return None
            error = (self.goal_pose[2]-state[2]+np.pi) % (2*np.pi)-np.pi
            command = np.zeros(8)
            if abs(error) > config['yaw_tolerance']:
                command[1] = np.clip(config['gain']*error, -config['max_w'], config['max_w'])
            kernel = self.navigation
            if kernel.enabled:
                arm_error = arm_end-state[5:11]
                velocity = np.clip(1.8*arm_error-.2*state[11:17], -kernel.vmax, kernel.vmax)
                lead = .12+.5*kernel.dt if kernel.arm_position_servo else kernel.dt
                # Match the target sent by checked_first_step in either arm
                # model. Stay inside the node's strict .03 rad feedback-lead
                # gate, including subtraction roundoff at nonzero joint poses.
                delta = np.clip(lead*velocity, np.minimum(arm_error, 0.), np.maximum(arm_error, 0.))
                delta = np.clip(delta, np.maximum(kernel.qmin-state[5:11], -.02),
                                np.minimum(kernel.qmax-state[5:11], .02))
                command[2:] = delta/lead
            return command

    def plan(self, state, reference, arm_reference, snapshot, now, refinement_deadline=None):
        began = time.monotonic()
        with self.plan_lock:
            with self.lock:
                # Progress can arrive after the caller captured its cycle time
                # but before these locks are acquired. Compare its source stamp
                # with the actual clock, and anchor this rollout to that same
                # time. Never clamp a clock rollback or extend source validity.
                plan_now = self.clock() if self.clock is not None else now
                path, diagnostics = self._reference(float(state[2]), plan_now)
                pending_local = None
                if diagnostics['reference_status'] == 'waiting_detour_handoff':
                    pending_local = self.route_track_at(plan_now, snapshot, state)
                    if pending_local is not None:
                        path, diagnostics = self._reference(float(state[2]), plan_now, current_local_detour=True)
                revision = self.revision
                if self.planned_revision != revision:
                    self.standby.previous = self.navigation.previous = None
                    self.planned_revision = revision
                if self.active and path is None:
                    return None, diagnostics
                kernel = self.navigation if self.active else self.standby
                tracking = None
                if self.active:
                    samples = np.asarray(diagnostics['native_base_samples'])
                    reference, arm_reference = samples[:, :4], np.asarray(diagnostics['native_arm_reference'])
                    tracking = dict(gear=diagnostics['native_gear'], resume_distance=self.resume_distance,
                        identity=(self.goal_stamp, self.native.start, self.native.epoch, self.revision,
                                  diagnostics['native_gear_block'], diagnostics['native_gear']),
                        base_samples=samples, yaw_hold_speed=self.yaw_hold_speed)
                    if refinement_deadline is not None:
                        tracking['refinement_deadline'] = refinement_deadline
                    if self.continue_observed_detour:
                        targets = self.forward_capture_targets(state, diagnostics['native_gear_block'],
                            diagnostics['native_phase'], diagnostics['native_time_scale'], samples[0])
                        if targets is not None:
                            tracking['forward_capture_targets'] = targets
                            path = self.native.refs[diagnostics['native_gear_block']]
                            headings = path[np.isfinite(path[:,2]),2]
                            if len(headings):
                                tracking['forward_capture_endpoint'] = (*path[-1,:2],headings[-1])
                            tracking['base_speed_limit'] = self.base_speed_limit
                    hit = self.detour_hit(plan_now, snapshot, state)
                    pass_guidance = self.pass_guidance_at(plan_now,snapshot,state)
                    if pass_guidance is not None:
                        tracking['pass_guidance'] = pass_guidance
                        tracking['base_speed_limit'] = self.base_speed_limit
                    if (self.continue_observed_detour and (hit is not None
                            or (snapshot is not None and getattr(snapshot, 'track_ids', ())))):
                        geometry = self._base_samples(diagnostics['native_phase'], 1.,
                                                      state[2], diagnostics['native_gear_block'])
                        tracking['detour_geometry'] = geometry
                        final_goal = self.final_gear_goal_at(plan_now,state)
                        if final_goal is not None:
                            tracking['final_gear_goal'] = final_goal
                        tracking['base_speed_limit'] = self.base_speed_limit
                        if hit is None:
                            local = pending_local or self.route_track_at(plan_now, snapshot, state, geometry)
                            if local is not None:
                                tracking['local_route_track'] = local
                                if pass_guidance is not None and local[0] != pass_guidance['track_id']:
                                    tracking.pop('pass_guidance',None)
                    if hit is not None and self.observed_detour is not None:
                        tracking['observed_detour_side'] = self.observed_detour['side']
                        diagnostics['observed_detour_track_id'] = self.observed_detour['identity'][2]
                        diagnostics['observed_detour_stamp'] = self.observed_detour['stamp']
                    if hit is not None:
                        tracking['base_obstruction'] = hit
                        tracking['base_speed_limit'] = self.base_speed_limit
                        if self.observed_detour is None:
                            target_id = self.clearance_track_at(plan_now, snapshot, state)
                            if target_id is not None:
                                tracking['clearance_track_id'] = target_id
            if tracking is not None and self.continue_observed_detour and isinstance(kernel,WholeBodyMPPI):
                approaching = kernel.unconfirmed_approach(state,snapshot,plan_now,tracking)
                diagnostics['unconfirmed_approach_slowdown'] = approaching
                if approaching:
                    tracking['approach_speed_limit'] = .5*kernel.limits['vmax']
            result, info = kernel.plan(state, reference, arm_reference, snapshot, plan_now,
                                      **({'tracking': tracking} if tracking is not None else {}))
            with self.lock:
                if revision != self.revision:
                    kernel.previous = None
                    result = None
                    diagnostics['reference_status'] = 'reference_changed_during_plan'
                elif self.active:
                    checked_now = self.clock() if self.clock is not None else now+time.monotonic()-began
                    if self.pending is not None and checked_now >= self.pending['native'].start:
                        kernel.previous = None
                        diagnostics['reference_status'] = 'reference_changed_during_plan'
                        return None, dict(info, **diagnostics)
                    phase, scale, error = self._phase(checked_now)
                    if error is not None:
                        result = None
                        diagnostics['reference_status'] = error+'_during_plan'
                    elif phase >= self.native.times[-1][-1]:
                        result = None
                        diagnostics['reference_status'] = 'native_reference_expired_during_plan'
                    elif int(np.searchsorted([t[-1] for t in self.native.times], phase, side='left')) != diagnostics['native_gear_block']:
                        result = None
                        diagnostics['reference_status'] = 'native_gear_changed_during_plan'
                    elif pending_local is not None and (
                            info.get('selection') not in ('obstruction_arc', 'obstruction_retreat') or
                            (info.get('base_obstruction_search') or {}).get('local_track_id') != pending_local[0]):
                        # A pending replacement cannot authorize nominal tracking
                        # back to the old curve through a generic fallback.
                        kernel.previous = None
                        diagnostics['reference_status'] = 'waiting_detour_handoff'
                        return None, diagnostics
                    elif (result is not None and info.get('selection') not in
                            ('detour_rejoin','obstruction_arc','obstruction_retreat','obstruction_yield',
                             'forward_capture','forward_capture_wait')
                            and self.frozen_reference_behind(state,diagnostics['native_gear_block'],
                                phase,scale,samples[0])):
                        # The checked geometric pass and current obstacle alternatives
                        # were tried first. This generic solution follows the old
                        # clock back behind the vehicle. Request a fresh native
                        # reference from the measured pose through the tracking fault.
                        kernel.previous = None
                        diagnostics['reference_status'] = 'frozen_reference_behind_delivered_pass'
                        return None, diagnostics
                    # A falling scale lets lagging feedback catch the reference.
                    # Rejecting each 100 Hz scale update would instead stop the
                    # tracker and increase that lag. Keep this sampled objective;
                    # collision times remain wall/ROS time, never virtual phase.
                if result is None:
                    kernel.previous = None
            return result, dict(info, **diagnostics)

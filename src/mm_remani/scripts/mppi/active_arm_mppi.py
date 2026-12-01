"""Whole-body sampling controller using REMANI geometry and observations.

The arm geometry is recomputed for every predicted configuration.  The native
ESDF and observed dynamic points are inputs; scenario truth is never imported.
Units are metres, seconds and radians.  This is a kinematic/lagged-velocity
model, not a torque controller or a continuous-time safety certificate.
"""
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import wraps
import ctypes
import math
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree


def _load_position_servo_library():
    """Optional small kernel; legacy velocity mode never calls this loader."""
    paths = (Path(__file__).resolve().parents[4]/'devel/lib/libmppi_position_servo.so',
             'libmppi_position_servo.so')
    for path in paths:
        try:
            library = ctypes.CDLL(str(path))
            function = library.mppi_position_servo
            vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, shape=(6,), flags='C_CONTIGUOUS')
            function.argtypes = [np.ctypeslib.ndpointer(dtype=np.float64, ndim=2,
                flags=('C_CONTIGUOUS', 'WRITEABLE')), ctypes.c_size_t, ctypes.c_void_p,
                vector, vector, vector, vector, ctypes.c_double]
            function.restype = ctypes.c_int
            # An older library remains usable through its arm-only ABI.
            function.whole_body = getattr(library, 'mppi_whole_body_servo', None)
            if function.whole_body is not None:
                function.whole_body.argtypes = [function.argtypes[0], ctypes.c_size_t,
                    ctypes.c_void_p, ctypes.c_void_p,
                    np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, shape=(7,), flags='C_CONTIGUOUS'),
                    vector, vector, vector, vector, ctypes.c_double]
                function.whole_body.restype = ctypes.c_int
            return function
        except (OSError, AttributeError):
            continue
    return None


def _load_legacy_velocity_library():
    """Optional equivalent velocity integrator; old/missing libraries fall back."""
    paths = (Path(__file__).resolve().parents[4]/'devel/lib/libmppi_position_servo.so',
             'libmppi_position_servo.so')
    for path in paths:
        try:
            function = ctypes.CDLL(str(path)).mppi_whole_body_legacy_velocity
            vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, shape=(6,), flags='C_CONTIGUOUS')
            function.argtypes = [np.ctypeslib.ndpointer(dtype=np.float64, ndim=2,
                flags=('C_CONTIGUOUS', 'WRITEABLE')), ctypes.c_size_t, ctypes.c_void_p,
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, shape=(7,), flags='C_CONTIGUOUS'),
                vector, vector, ctypes.c_double]
            function.restype = ctypes.c_int
            return function
        except (OSError, AttributeError):
            continue
    return None


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def reuse_plan_geometry(method):
    """Scope one exact joint batch and fixed integration limits to one plan."""
    @wraps(method)
    def scoped(self, *args, **kwargs):
        self._plan_geometry_cache = None
        self._plan_velocity_parameters = None
        self._plan_geometry_active = True
        try:
            return method(self, *args, **kwargs)
        finally:
            self._plan_geometry_active = False
            self._plan_geometry_cache = None
            self._plan_velocity_parameters = None
    return scoped


class SnapshotCacheMiss(ValueError):
    """A valid delta needs a full field; this is not a tracking fault."""


@dataclass
class Snapshot:
    header: np.ndarray
    distance: np.ndarray
    groups: list
    hold_obstacle_endpoint_in_preview: bool = False
    track_ids: tuple = ()  # Parallel to groups, from native v3 wire column 7.
    # Scan time and observed planar bounds at the start of each stationary interval.
    stationary_since: dict = field(default_factory=dict)
    stationary_interruptions: dict = field(default_factory=dict)
    # Consecutive still observations supporting contraction of the preview tail.
    stationary_preview_weight: dict = field(default_factory=dict)

    # Non-wire identity, reset on a broken or invalid input sequence.
    observation_series: object = None

    STATIONARY_PREVIEW_DWELL_S = .30

    @staticmethod
    def _same_observed_surface(anchor, tree, resolution):
        # Both scans must still cover the same object. A shared corner of a
        # passing object, or the same ID on a translated body, is insufficient.
        edges = np.array([tree.mins[:2] - anchor.mins[:2], tree.maxes[:2] - anchor.maxes[:2]])
        # Changes to visible extent can move just one edge. Translation moves
        # both edges together; reject that component even below one cell.
        translation = np.maximum(0., edges.min(axis=0)) + np.minimum(0., edges.max(axis=0))
        if (min(len(anchor.data), len(tree.data)) < 3 or np.max(np.abs(edges)) > resolution or
                np.linalg.norm(translation) > .2 * resolution):
            return False
        tolerance = .5 * resolution
        for old, new in ((anchor, tree), (tree, anchor)):
            distances = old.query(new.data, k=1, distance_upper_bound=tolerance)[0]
            if np.sum(np.isfinite(distances)) <= len(distances) // 2:
                return False
        return True

    @staticmethod
    def _same_visible_face(anchor, tree, resolution):
        """Match a finite, still visible vertical face after a visibility change.

        A person's sparse returns or an unbounded planar patch are ambiguous.
        Require support across height and both endpoints of this face.
        """
        old, new = anchor.data, tree.data
        if min(len(old),len(new)) < 12:
            return False
        centered = new[:,:2]-np.mean(new[:,:2],axis=0)
        _, axes = np.linalg.eigh(centered.T@centered)
        normal, tangent = axes[:,0],axes[:,1]
        plane_coordinates = new[:,:2]@normal
        if np.ptp(plane_coordinates) > .25*resolution:
            return False
        plane = np.median(plane_coordinates)
        old_normal = old[:,:2]@normal
        if min(abs(old_normal.min()-plane),abs(old_normal.max()-plane)) > .15*resolution:
            return False
        face = old[np.abs(old_normal-plane) <= .25*resolution]
        if len(face)<12:
            return False
        # The former adjoining face can contain the previously observed
        # corner even when the range image sparsely sampled this face.
        old_side,new_side = old[:,:2]@tangent,new[:,:2]@tangent
        if min(np.ptp(face[:,:2]@tangent),np.ptp(new_side),np.ptp(face[:,2]),np.ptp(new[:,2])) < 4.*resolution:
            return False
        side_shift = np.array([new_side.min()-old_side.min(),new_side.max()-old_side.max()])
        translation = max(0.,side_shift.min())+min(0.,side_shift.max())
        if np.max(np.abs(side_shift)) > resolution or abs(translation) > .2*resolution:
            return False
        overlap = min(face[:,2].max(),new[:,2].max())-max(face[:,2].min(),new[:,2].min())
        if overlap < .75*min(np.ptp(face[:,2]),np.ptp(new[:,2])):
            return False
        # A sparse line near a wall does not establish that the surface is
        # unchanged. Check coverage in three dimensions within a map voxel.
        distances = cKDTree(face).query(new,k=1,distance_upper_bound=resolution)[0]
        return np.count_nonzero(np.isfinite(distances)) >= .6*len(new)

    @classmethod
    def decode(cls, wire, previous=None):
        a = np.asarray(wire, dtype=np.float64)
        if a.size < 32 or not np.isfinite(a).all() or tuple(a[:2]) != (3., 1.):
            raise ValueError('invalid native collision snapshot')
        h = a[:32].copy()
        shape = tuple(int(v) for v in h[5:8])
        nb, nd = int(h[12]), int(h[13])
        prefix = 32 + 7 * (nb + nd)
        if (min(shape) < 2 or nb < 1 or nd < 0 or h[11] <= 0 or
                not np.array_equal(h[5:8], shape) or int(np.prod(shape)) > 500000 or
                nb != h[12] or nd != h[13] or np.any(h[25:28] < 0)):
            raise ValueError('invalid native collision dimensions')
        cells = int(np.prod(shape))
        if a.size != prefix + (cells if h[20] == 1 else 0):
            raise ValueError('incomplete native collision snapshot')
        if h[20] == 1:
            field = a[prefix:].reshape(shape).copy()
        elif previous is not None and np.array_equal(h[[5,6,7,8,9,10,11,14,17]], previous.header[[5,6,7,8,9,10,11,14,17]]):
            field = previous.distance
        else:
            raise SnapshotCacheMiss('delta without identical cached ESDF')
        dynamic = a[32 + 7 * nb:prefix].reshape((-1, 7))
        groups = []
        track_ids = []
        if len(dynamic):
            keys = np.unique(dynamic[:, 3:7], axis=0)
            for key in keys:
                pts = dynamic[np.all(dynamic[:, 3:7] == key, axis=1), :3]
                groups.append((key[:3].copy(), cKDTree(pts)))
                track_ids.append(key[3])
        stationary_since = {}
        interruptions = {}
        preview_weight = {}
        scan_stamp = h[18]
        if h[19] == 1 and h[4] == 1 and groups:
            id_counts = Counter(track_ids)
            history = {}
            interrupted = {}
            previous_trees = {}
            if (previous is not None and previous.header[19] == 1 and
                    0. <= scan_stamp - previous.header[18] <= h[15]):
                history = previous.stationary_since
                interrupted = previous.stationary_interruptions
                previous_trees = dict(zip(previous.track_ids, (g[1] for g in previous.groups)))
            for track_id, (velocity, tree) in zip(track_ids, groups):
                if id_counts[track_id] != 1 or track_id <= 0 or not track_id.is_integer():
                    continue
                interval = history.get(track_id)
                evidence = interrupted.get(track_id)
                moving = np.any(velocity)
                if (moving and interval is not None and
                        previous.header[18] - interval[0] >= cls.STATIONARY_PREVIEW_DWELL_S):
                    evidence = (previous.header[18], previous_trees[track_id], interval)
                if evidence is not None and scan_stamp-evidence[0] <= cls.STATIONARY_PREVIEW_DWELL_S+1e-6:
                    shift = np.linalg.norm(velocity)*cls.STATIONARY_PREVIEW_DWELL_S
                    same = shift <= h[11] and cls._same_observed_surface(evidence[1],tree,h[11])
                    # Viewing a previously stationary finite face from a new
                    # side can shift the *visible centroid* by more than one
                    # cell. Trust a returning zero only when the measured
                    # face itself stayed put throughout the interruption.
                    if (not same and shift <= 2.*h[11] and
                            evidence[0]-evidence[2][0] >= h[16]):
                        same = cls._same_visible_face(evidence[1],tree,h[11])
                    if not same:
                        evidence = None
                else:
                    evidence = None
                if evidence is not None:
                    if moving:
                        interruptions[track_id] = evidence
                    else:
                        interval = evidence[2]
                if moving:
                    # Keep every nonzero velocity strict, including a single
                    # discrepant scan of a previously stationary surface.
                    continue
                bounds = (tree.mins[:2], tree.maxes[:2])
                since, anchor = interval if interval is not None else (scan_stamp, bounds)
                # A newly visible edge can change the person's width. A shift
                # shared by both edges is observed translation, even when two
                # successive footprints of a wide object still overlap.
                low_shift, high_shift = bounds[0]-anchor[0], bounds[1]-anchor[1]
                translation = (np.maximum(0., np.minimum(low_shift, high_shift)) +
                               np.minimum(0., np.maximum(low_shift, high_shift)))
                if np.linalg.norm(translation) > h[11]:
                    since, anchor = scan_stamp, bounds
                stationary_since[track_id] = (since, anchor)
                # A restored face identity is useful for passing guidance.
                # Its first zero-speed scan after motion still starts a new
                # margin ramp. A field refresh with the same scan adds zero.
                weight = 0.
                if track_id in history and history[track_id][0] == since:
                    dt = scan_stamp - previous.header[18]
                    increment = min(dt / cls.STATIONARY_PREVIEW_DWELL_S, 1. / 3.)
                    weight = min(1., previous.stationary_preview_weight.get(track_id, 0.) + increment)
                preview_weight[track_id] = weight
        continuous = (previous is not None and previous.header[4]==h[4]==1.
                      and previous.header[19]==h[19]==1. and h[11]==previous.header[11]
                      and 0. <= h[3]-previous.header[3] <= h[15]
                      and h[2]>=previous.header[2] and h[14]>=previous.header[14]
                      and np.all(h[29:32]>=previous.header[29:32]))
        series = previous.observation_series if continuous else object()
        return cls(h, field, groups, track_ids=tuple(track_ids), observation_series=series,
                   stationary_since=stationary_since, stationary_interruptions=interruptions,
                   stationary_preview_weight=preview_weight)

    def fresh(self, now):
        h = self.header
        return bool(h[4] == 1 and (h[28] == 0 or h[19] == 1) and
                    -.05 <= now - h[3] <= h[15] and
                    (h[28] == 0 or -.05 <= now - h[18] <= h[15]))

    def confirmed_single_stationary_track(self, identity):
        interval = self.stationary_since.get(identity)
        return bool(self.header[28] == 1 and self.header[19] == 1
                    and interval is not None and self.track_ids == (identity,)
                    and len(self.groups) == 1 and not np.any(self.groups[0][0])
                    and self.header[18]-interval[0] >= self.STATIONARY_PREVIEW_DWELL_S)

    def query(self, spheres, time):
        """Physical surface gap and soft penalty, for (..., sphere, xyz/r)."""
        s = np.asarray(spheres)
        points = s[..., :3]
        h = self.header
        f = (points - h[8:11]) / h[11] - .5
        shape = np.array(self.distance.shape)
        inside = np.all((f >= 0) & (f < shape - 1), axis=-1)
        # Same trilinear interpolant; keep the original domain rejection below.
        d = map_coordinates(self.distance, np.moveaxis(f, -1, 0),
                            order=1, prefilter=False, mode='nearest')
        d = np.where(inside, d, -1e3)
        # The native fixed structure includes one resolution of margin.
        radii = s[..., 3].copy()
        radii[..., :47] += h[11]
        age=np.broadcast_to(np.asarray(time)-h[18],s.shape[:-2])
        if self.groups:
            forecast_ok = age >= -.05
            if not self.hold_obstacle_endpoint_in_preview:
                forecast_ok = forecast_ok & (age <= h[16]+1e-9)
            d=np.where(forecast_ok[...,None],d,-1e3)
            future = np.maximum(0., age)
            # The long vehicle preview keeps the final predicted surface.
            # A moving surface and its uncertainty stop at the same forecast
            # endpoint. Newly stationary tracks retain their existing dwell rule.
            motion_time = np.minimum(future, h[16]) if self.hold_obstacle_endpoint_in_preview else future
            for idx, (velocity, tree) in enumerate(self.groups):
                margin_time = future
                if self.hold_obstacle_endpoint_in_preview:
                    if np.any(velocity):
                        margin_time = motion_time
                    elif idx < len(self.track_ids):
                        weight = self.stationary_preview_weight.get(self.track_ids[idx], 0.)
                        margin_time = future - weight * (future - motion_time)
                uncertainty = h[25] + h[26]*margin_time + .5*h[27]*margin_time**2
                moved = points-motion_time[..., None, None]*velocity
                # AABB distance is a lower bound on nearest-point distance.
                offset = np.maximum(np.maximum(tree.mins-moved, moved-tree.maxes), 0.)
                lower = np.sqrt(np.sum(offset*offset, axis=-1))-uncertainty[..., None]
                # One actual point provides an upper bound on the minimum gap.
                offset = moved-tree.data[0]
                sample_gap = np.sqrt(np.sum(offset*offset, axis=-1))-uncertainty[..., None]-radii
                upper_gap = np.minimum(np.min(d-radii, axis=-1), np.min(sample_gap, axis=-1))
                # Query every sphere that could change the global minimum OR
                # the soft penalty. Equality and a roundoff guard are included.
                threshold = np.minimum(d, np.maximum(upper_gap[..., None]+radii, radii+.08))
                needed = lower <= threshold+1e-10
                if np.any(needed):
                    nearest = tree.query(moved[needed], k=1)[0]
                    margin = np.broadcast_to(uncertainty[..., None], d.shape)[needed]
                    d[needed] = np.minimum(d[needed], nearest-margin)
        gap = np.min(d-radii, axis=-1)
        soft = np.sum(np.maximum(0., radii + .08 - d)**3, axis=-1) * 180.
        return gap, soft


class WholeBodyMPPI:
    SIDE_CRUISE_MPS = .16

    def __init__(self, model, limits, arm_limits, postures, enabled=True, seed=11,
                 horizon=20, step=.1, random_samples=8, arm_position_servo=False):
        self.model, self.limits = model, limits
        self.qmin, self.qmax, self.vmax, self.amax = [np.asarray(x, dtype=float) for x in arm_limits]
        self.postures = np.asarray(postures, dtype=float)
        self.enabled = enabled
        self.seed = seed
        self.rng = np.random.RandomState(self.seed)
        self.H, self.dt, self.random_samples = horizon, step, random_samples
        if not math.isfinite(step) or step <= 0.:
            raise ValueError('positive finite control period required')
        # Keep integral multiples of 50 ms on their intended sample grid.
        ratio = np.nextafter(step/.05, -np.inf)
        self.collision_substeps = max(2, math.ceil(ratio))
        self.collision_dt = step/self.collision_substeps
        # Optional nominal simulator response, never a calibrated Piper model.
        self.arm_position_servo = bool(arm_position_servo)
        self._servo_native = _load_position_servo_library() if self.arm_position_servo else None
        self._legacy_native = None if self.arm_position_servo else _load_legacy_velocity_library()
        self.previous = None
        self._obstruction_side = None
        self._delivered_arc = None
        self._approach_observation = None
        self._approach_until = -np.inf

        self.last_published_base = None
        self._detour_ramp_until = -np.inf
        self._switch_evidence = None
        self._track_surfaces = []
        self._tracking_key = None
        self._tracking_capture = False
        self._tracking_gear = None
        # Populated only for a subscribed, rate-limited visualization cycle.
        # Reuse evaluated states; never rerun a rollout or a collision query.
        self.capture_rollouts = False
        self.collect_search_batches = False
        self.visual_rollouts = None

    def record_visual_rollouts(self, states, valid, reset=False):
        if not self.capture_rollouts:
            return
        if self.visual_rollouts is not None and (self.collect_search_batches or not reset):
            old, old_flags = self.visual_rollouts
            room = 32-len(old)
            if room <= 0:
                return
            new = states[:room, :64, :3]
            # Repeating the endpoint adds no drawn segment when batches have
            # different horizons (e.g. a checked brake after a moving arc).
            length = max(old.shape[1], new.shape[1])
            if old.shape[1] < length:
                old = np.pad(old, ((0,0),(0,length-old.shape[1]),(0,0)), mode='edge')
            if new.shape[1] < length:
                new = np.pad(new, ((0,0),(0,length-new.shape[1]),(0,0)), mode='edge')
            candidates = np.concatenate((old, new))
            flags = np.concatenate((old_flags, valid[:room]))
        else:
            candidates = states[:32, :64, :3].copy()
            flags = np.asarray(valid[:32], dtype=bool).copy()
        self.visual_rollouts = candidates, flags

    def record_checked_pass(self, states, accepted=None, pending=()):
        """Render mandatory clearance checks once; later untested choices have no verdict."""
        if not self.capture_rollouts:
            return
        passed = np.zeros(len(states), dtype=bool)
        if accepted is not None:
            passed[accepted] = True
        if len(pending):
            checked = np.ones(len(states), dtype=bool)
            checked[pending] = False
            states, passed = states[checked], passed[checked]
        self.record_visual_rollouts(states, passed)

    def position_target(self, state, controls):
        """Map velocity intent to a bounded position lead for one control period.

        The .12 s position loop and .12 s velocity loop describe the simulator.
        Use self.dt even when prediction is subdivided into smaller steps. The
        position lead is explicitly capped at .03 rad before joint bounds.
        """
        q = np.asarray(state)[..., 5:11]
        velocity = np.minimum(np.maximum(np.asarray(controls)[..., 2:], -self.vmax), self.vmax)
        lead = np.minimum(np.maximum((.12+.5*self.dt)*velocity, -.03), .03)
        return np.minimum(np.maximum(q+lead, self.qmin), self.qmax)

    def _advance_base(self, state, controls, dt):
        """Original base arithmetic, shared by velocity and position arm modes."""
        z = np.asarray(state).copy()
        u = np.asarray(controls).copy()
        c = self.limits
        h = c['track']/2
        scale = np.maximum.reduce([np.ones(u.shape[:-1]), np.abs(u[...,0])/c['vmax'],
            np.abs(u[...,1])/c['wmax'], np.abs(u[...,0]-h*u[...,1])/c['wheel_v'],
            np.abs(u[...,0]+h*u[...,1])/c['wheel_v']])
        u[...,:2] /= scale[...,None]
        da = (u[...,:2]-z[...,3:5])/.12
        scale = np.maximum.reduce([np.ones(u.shape[:-1]),np.abs(da[...,0])/c['accel'],
            np.abs(da[...,1])/c['angular_accel'],np.abs(da[...,0]-h*da[...,1])/c['wheel_a'],
            np.abs(da[...,0]+h*da[...,1])/c['wheel_a']])
        vv = z[...,3:5] + dt*da/scale[...,None]
        mid = (z[...,3:5]+vv)/2
        angle = z[...,2] + dt*mid[...,1]/2
        z[...,0] += dt*mid[...,0]*np.cos(angle)
        z[...,1] += dt*mid[...,0]*np.sin(angle)
        z[...,2] = wrap(z[...,2]+dt*mid[...,1])
        z[...,3:5] = vv
        return z, u

    def _advance_position_arm(self, z, target, dt):
        """In-place nominal servo integration; target=None means velocity braking."""
        if self._servo_native is None:
            return self._advance_position_arm_numpy(z, target, dt)
        if (not isinstance(z, np.ndarray) or z.dtype != np.float64 or z.ndim < 1
                or z.shape[-1] != 17 or not z.flags.c_contiguous or not z.flags.writeable):
            raise ValueError('native servo state requires writable contiguous float64 (...,17)')
        flat = z.reshape((-1, 17))
        target_array = (None if target is None else
            np.ascontiguousarray(np.broadcast_to(target, z.shape[:-1]+(6,)), dtype=np.float64))
        bounds = tuple(np.ascontiguousarray(value, dtype=np.float64)
                       for value in (self.qmin, self.qmax, self.vmax, self.amax))
        if any(value.shape != (6,) for value in bounds):
            raise ValueError('native servo limits require six joints')
        status = self._servo_native(flat, len(flat), None if target_array is None else target_array.ctypes.data,
                                    *bounds, dt)
        if status:
            raise ValueError('native position servo rejected invalid inputs: '+str(status))
        return z

    def _advance_position_arm_numpy(self, z, target, dt):
        """Original 10 ms NumPy integration retained for fallback and equivalence."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('positive finite position-servo integration step required')
        count = max(1, int(math.ceil(dt/.01)))
        step = dt/count
        for _ in range(count):
            q, velocity = z[..., 5:11].copy(), z[..., 11:17].copy()
            desired = np.zeros_like(velocity) if target is None else (target-q)/.12
            lower = -np.minimum(self.vmax, np.sqrt(2*self.amax*np.maximum(q-self.qmin, 0.)))
            upper = np.minimum(self.vmax, np.sqrt(2*self.amax*np.maximum(self.qmax-q, 0.)))
            desired = np.minimum(np.maximum(desired, lower), upper)
            acceleration = np.minimum(np.maximum((desired-velocity)/.12, -self.amax), self.amax)
            next_velocity = velocity+step*acceleration
            z[..., 5:11] = q+step*(velocity+next_velocity)/2
            z[..., 11:17] = next_velocity
        return z

    def _advance_position(self, state, controls, target, dt):
        """One base update plus unchanged 10 ms arm steps, on a fresh state copy."""
        function = getattr(self._servo_native, 'whole_body', None)
        if function is None:
            shape = np.asarray(state).shape[:-1]+(8,)
            u = np.zeros(shape) if controls is None else np.broadcast_to(controls, shape)
            z, _ = self._advance_base(state, u, dt)
            return self._advance_position_arm(z, target, dt)
        z = np.asarray(state).copy(order='C')
        if z.dtype != np.float64 or z.ndim < 1 or z.shape[-1] != 17:
            raise ValueError('native servo state requires float64 (...,17)')
        flat = z.reshape((-1, 17))
        u = (None if controls is None else np.ascontiguousarray(
            np.broadcast_to(controls, z.shape[:-1]+(8,)), dtype=np.float64))
        goal = (None if target is None else np.ascontiguousarray(
            np.broadcast_to(target, z.shape[:-1]+(6,)), dtype=np.float64))
        base = np.array([self.limits[key] for key in
            ('track', 'vmax', 'wmax', 'wheel_v', 'accel', 'angular_accel', 'wheel_a')], dtype=np.float64)
        bounds = tuple(np.ascontiguousarray(value, dtype=np.float64)
                       for value in (self.qmin, self.qmax, self.vmax, self.amax))
        if any(value.shape != (6,) for value in bounds):
            raise ValueError('native servo limits require six joints')
        status = function(flat, len(flat), None if u is None else u.ctypes.data,
                          None if goal is None else goal.ctypes.data, base, *bounds, dt)
        if status:
            raise ValueError('native whole-body servo rejected invalid inputs: '+str(status))
        return z

    def advance(self, state, controls, dt=None, arm_target=None):
        if dt is None and self.dt > .12:
            # A full forward-Euler step longer than the base response time
            # overshoots small velocity changes when generating proposals.
            if self.arm_position_servo and arm_target is None:
                arm_target = self.position_target(state, controls)
            for _ in range(self.collision_substeps):
                state = self._advance_step(state, controls, self.collision_dt, arm_target)
            return state
        dt = self.dt if dt is None else dt
        return self._advance_step(state, controls, dt, arm_target)

    def _advance_step(self, state, controls, dt, arm_target):
        if self.arm_position_servo:
            target = self.position_target(state, controls) if arm_target is None else np.asarray(arm_target)
            return self._advance_position(state, controls, target, dt)
        if arm_target is not None:
            raise ValueError('explicit position target requires arm_position_servo')
        if (self._legacy_native is not None and np.asarray(state).dtype == np.float64
                and np.asarray(controls).dtype == np.float64):
            z = np.asarray(state).copy(order='C')
            if z.ndim < 1 or z.shape[-1] != 17:
                raise ValueError('native velocity state requires float64 (...,17)')
            flat = z.reshape((-1, 17))
            u = np.ascontiguousarray(np.broadcast_to(controls, z.shape[:-1]+(8,)))
            parameters = getattr(self, '_plan_velocity_parameters', None)
            if parameters is None:
                base = np.array([self.limits[key] for key in
                    ('track', 'vmax', 'wmax', 'wheel_v', 'accel', 'angular_accel', 'wheel_a')], dtype=np.float64)
                bounds = tuple(np.ascontiguousarray(value, dtype=np.float64)
                               for value in (self.vmax, self.amax))
                if any(value.shape != (6,) for value in bounds):
                    raise ValueError('native velocity limits require six joints')
                if getattr(self, '_plan_geometry_active', False):
                    self._plan_velocity_parameters = (base, bounds)
            else:
                base, bounds = parameters
            status = self._legacy_native(flat, len(flat), u.ctypes.data, base, *bounds, dt)
            if status:
                raise ValueError('native legacy velocity rejected invalid inputs: '+str(status))
            return z
        return self._advance_legacy_numpy(state, controls, dt)

    def _advance_legacy_numpy(self, state, controls, dt):
        """Unchanged legacy arithmetic for old libraries and numeric comparison."""
        z, u = self._advance_base(state, controls, dt)
        qa, va = z[...,5:11].copy(), z[...,11:17].copy()
        target_v = np.minimum(np.maximum(u[...,2:], -self.vmax), self.vmax)
        va2 = va + np.minimum(np.maximum(target_v-va, -self.amax*dt), self.amax*dt)
        z[...,5:11] = qa + dt*(va+va2)/2
        z[...,11:17] = va2
        return z

    def advance_position_brake(self, state, dt=None):
        """Zero base velocity target and zero desired joint velocity after expiry."""
        if not self.arm_position_servo:
            raise ValueError('position braking requires arm_position_servo')
        dt = self.dt if dt is None else dt
        return self._advance_position(state, None, None, dt)

    def _tracking_state(self, state, tracking):
        """Measured geometry selects capture; phase/scale never select a mode."""
        key = gear = None
        samples = None
        resume = None
        if tracking is not None:
            gear = tracking['gear']
            key = tracking['identity']
            samples = np.asarray(tracking['base_samples'], dtype=float)
            resume = float(tracking['resume_distance'])
            if (gear not in (-1, 1) or samples.shape != (self.H+1, 6)
                    or not np.isfinite(samples).all() or not np.isfinite(resume) or resume < 0.):
                raise ValueError('invalid native timed tracking reference')
        changed = key != self._tracking_key or gear != self._tracking_gear
        previous_capture = self._tracking_capture
        if changed:
            self._tracking_key, self._tracking_gear = key, gear
            self._tracking_capture = False
        if tracking is None:
            self._tracking_capture = False
        else:
            delta = samples[0, :2]-state[:2]
            lateral = -np.sin(state[2])*delta[0]+np.cos(state[2])*delta[1]
            self._tracking_capture = bool(np.linalg.norm(delta) > .7*resume
                if self._tracking_capture else abs(lateral) > resume)
        if changed or previous_capture != self._tracking_capture:
            self.previous = None
        return gear, self._tracking_capture, resume, samples

    def _native_base_guide(self, states, target, scales, angles, gear, capture, resume, yaw_hold_speed):
        """Track one virtual-time pose, including after its clock is stopped.

        Body-frame trajectory feedback uses signed speed for reverse travel.
        At zero feedforward, this law alone cannot remove pure lateral error;
        capture that same pose when lateral error leaves the native recovery
        envelope, then return to pose tracking inside it. This geometric mode
        and its hysteresis are identical at every clock scale. Each rollout
        owns its own capture state and cannot advance the measured stage.
        """
        delta = target[:2]-states[:, :2]
        c, s = np.cos(states[:, 2]), np.sin(states[:, 2])
        ex, ey = c*delta[:, 0]+s*delta[:, 1], -s*delta[:, 0]+c*delta[:, 1]
        distance = np.linalg.norm(delta, axis=1)
        capture = np.where(capture, distance > .7*resume, np.abs(ey) > resume)
        # Match mm_controller's hold-yaw convention at a zero-speed singularity.
        yaw_error = (wrap(target[2]-states[:, 2]) if target[5] > yaw_hold_speed
                     else np.zeros(len(states)))
        yaw_error = wrap(yaw_error+angles)
        v = target[3]*np.cos(yaw_error)+.9*ex
        w = target[4]+target[3]*ey+1.8*yaw_error
        bearing = wrap(np.arctan2(delta[:, 1], delta[:, 0])+
                       (np.pi if gear < 0 else 0.)+angles-states[:, 2])
        v = np.where(capture, gear*.9*distance*np.maximum(0., np.cos(bearing)), v)
        w = np.where(capture, 2.*bearing, w)
        return np.c_[np.clip(v, -self.limits['vmax'], self.limits['vmax'])*scales,
                     np.clip(w, -self.limits['wmax'], self.limits['wmax'])], capture

    def _forward_base_guide(self, states, points, gear, scales, tracking):
        delta = points-states[:,:2]
        distance = np.linalg.norm(delta,axis=1)
        error = wrap(np.arctan2(gear*delta[:,1],gear*delta[:,0])-states[:,2])
        speed = self.SIDE_CRUISE_MPS
        if tracking.get('base_speed_limit') is not None:
            speed = min(speed,tracking['base_speed_limit'])
        v = gear*np.minimum(speed,.9*distance)*np.cos(error)*scales
        w = np.clip(2.*error,-self.limits['wmax'],self.limits['wmax'])
        controls = np.c_[v,w]
        controls[(scales <= 0.) | (speed <= .001) | (distance <= tracking['resume_distance'])
                 | (np.abs(error) >= np.pi/2)] = 0.
        endpoint = tracking.get('forward_capture_endpoint')
        if endpoint is not None and speed > .001:
            end_error = wrap(endpoint[2]-states[:,2])
            arrived = ((scales > 0.) & (distance <= tracking['resume_distance'])
                       & (np.linalg.norm(points-np.asarray(endpoint[:2]),axis=-1) < 1e-6)
                       & (np.abs(end_error) < np.pi/2))
            controls[arrived,1] = np.clip(1.8*end_error[arrived],-self.limits['wmax'],self.limits['wmax'])
        return controls

    def _base_guide(self, states, reference, near, delta, goal_dist, scales, angles):
        """Unchanged spatial guide for non-native/standby callers."""
        direction = np.where(reference[near, 3] < -.01, -1., 1.)
        desired = np.arctan2(delta[:, 1], delta[:, 0])+np.where(direction < 0, np.pi, 0.)+angles
        error = wrap(desired-states[:, 2])
        speed = np.minimum(np.minimum(self.limits['vmax'],
            np.maximum(.08, np.abs(reference[near, 3]))), .9*goal_dist)
        controls = np.c_[direction*speed*scales*np.maximum(0., np.cos(error)),
                         np.clip(2.*error, -self.limits['wmax'], self.limits['wmax'])]
        end = goal_dist < .025
        controls[end, 0] = 0.
        controls[end, 1] = np.clip(1.8*wrap(reference[-1, 2]-states[end, 2]),
                                 -self.limits['wmax'], self.limits['wmax'])
        return controls

    def guide(self, state, reference, speed_scale=1., angle_offset=0., tracking=None):
        gear, capture, resume, samples = self._tracking_state(state, tracking)
        if tracking is not None:
            spatial = tracking.get('forward_capture_targets')
            if spatial is not None:
                point = spatial[0] if len(spatial) else state[:2]
                return self._forward_base_guide(np.asarray(state)[None],point,gear,speed_scale,tracking)[0]
            controls, _ = self._native_base_guide(np.asarray(state)[None], samples[0],
                speed_scale, angle_offset, gear, capture, resume, tracking['yaw_hold_speed'])
            return controls[0]
        pos = state[:2]
        d = np.linalg.norm(reference[:,:2]-pos, axis=1)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(reference[:,:2], axis=0), axis=1))]
        d[arc > .30] = np.inf
        k = int(np.argmin(d))
        # Restrict this prototype to the selected reference's current gear.
        end = min(len(reference)-1, k+1)
        while end+1 < len(reference) and np.linalg.norm(reference[end,:2]-pos) < .30:
            end += 1
        delta = reference[end,:2]-pos
        goal_dist = np.linalg.norm(reference[-1,:2]-pos)
        controls = self._base_guide(np.asarray(state)[None], reference, np.array([k]),
            delta[None], np.array([goal_dist]), speed_scale, angle_offset)
        return controls[0]

    def proposals(self, state, reference, arm_reference, base_modes=None, tracking=None,
                  reference_arm_only=False):
        gear, measured_capture, resume, samples = self._tracking_state(state, tracking)
        targets = [np.asarray(arm_reference), state[5:11]]
        if self.enabled:
            targets.extend(self.postures)
        else:
            targets = [state[5:11]]
        if reference_arm_only:
            targets = targets[:1]
        unique=[]
        for target in targets:
            target = np.broadcast_to(np.asarray(target, dtype=float), (self.H, 6))
            if not np.isfinite(target).all():
                raise ValueError('nonfinite arm reference')
            if not any(np.max(np.abs(target-other))<1e-7 for other in unique):unique.append(target)
        targets=unique
        labels=[]
        # First keep the base close to its nominal motion and vary arm shape.
        # Then evaluate slowdown, small steering and reverse alternatives.
        spatial = None if tracking is None else tracking.get('forward_capture_targets')
        if spatial is not None:
            if base_modes is None:
                points = [xy for xy in spatial for _ in range(2)]+[state[:2]]
                base_modes = [(1.,0.),(.5,0.)]*len(spatial)+[(0.,0.)]
            else:
                points = [spatial[0] if len(spatial) else state[:2]]*len(base_modes)
            spatial = np.tile(points,(len(targets),1))
        base_modes = ([(1.,0.),(.65,0.),(0.,0.),(.8,-.50),(.8,.50),(-.55,0.)]
                      if base_modes is None else base_modes)
        target_rows=[];scales=[];angles=[]
        for arm_id,target in enumerate(targets):
            for scale,angle in base_modes:
                target_rows.append(target);scales.append(scale);angles.append(angle)
                labels.append((arm_id,np.sign(angle)))
        target_rows=np.asarray(target_rows);scales=np.asarray(scales);angles=np.asarray(angles)
        z=np.tile(state,(len(labels),1));controls=np.empty((len(labels),self.H,8))
        capture = np.full(len(labels), measured_capture, dtype=bool)
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(reference[:,:2],axis=0),axis=1))]
        for k in range(self.H):
            if spatial is not None:
                ub = self._forward_base_guide(z,spatial,gear,scales,tracking)
            elif tracking is not None:
                ub, capture = self._native_base_guide(z, samples[k], scales, angles,
                    gear, capture, resume, tracking['yaw_hold_speed'])
            else:
                distances=np.sum((z[:,None,:2]-reference[None,:,:2])**2,axis=2)
                distances[:, arc > .30+(k+1)*self.dt*self.limits['vmax']] = np.inf
                near=np.argmin(distances,axis=1)
                look=np.minimum(len(reference)-1,np.searchsorted(arc,arc[near]+.30))
                delta=reference[look,:2]-z[:,:2]
                goal_dist=np.linalg.norm(reference[-1,:2]-z[:,:2],axis=1)
                ub = self._base_guide(z, reference, near, delta, goal_dist, scales, angles)
            ua=np.clip(1.8*(target_rows[:,k,:]-z[:,5:11])-.2*z[:,11:17],-self.vmax,self.vmax)
            if not self.enabled:ua[:]=0.
            controls[:,k]=np.c_[ub,ua];z=self.advance(z,controls[:,k])
        if spatial is None and self.previous is not None and len(base_modes)>1:
            controls=np.concatenate([controls,np.r_[self.previous[1:],self.previous[-1:]][None]])
            labels.append((-1,0))
        return controls, labels

    def spheres(self, state):
        return self.model.body_spheres_batch(state[...,5:11], state[...,:3])

    def configuration_gap(self,spheres,q):
        # These three checks are invariant to planar base translation/yaw.
        # Base alternatives often share identical arm states: evaluate each q
        # once in the native frame, then restore the candidate/time ordering.
        # External obstacles still use every rollout's global spheres above.
        unique, inverse = np.unique(q, axis=0, return_inverse=True)
        return self.model.configuration_gaps_batch(unique)[inverse]

    def collision_geometry(self, state):
        """Reuse exact body-frame arm geometry; keep every world/time sample."""
        geometry = getattr(self.model, '_configuration_geometry_batch', None)
        transform = getattr(self.model, '_base_transform', None)
        if not callable(geometry) or not callable(transform):
            spheres = self.spheres(state)
            return spheres, self.configuration_gap(spheres, state[:, 5:11])
        unique, inverse = np.unique(state[:, 5:11], axis=0, return_inverse=True)
        active = getattr(self, '_plan_geometry_active', False)
        cached = getattr(self, '_plan_geometry_cache', None) if active else None
        if cached is not None and np.array_equal(unique, cached[0]):
            local, configuration = cached[1:]
        else:
            local, configuration = geometry(unique)
            if active:
                self._plan_geometry_cache = (unique, local, configuration)
        spheres = transform(local[inverse], state[:, :3])
        return spheres, configuration[inverse]

    def start_detour_ramp(self, tracking, now):
        # Keep the same rates while resuming native tracking, long enough for
        # a complete reversal in linear or angular speed on the current limits.
        self._detour_ramp_until = now+2.*max(self.limits['vmax']/self.limits['accel'],
                                            self.limits['wmax']/self.limits['angular_accel'])
        return dict(tracking, rolling_detour=True)

    def shape_detour_controls(self, controls, state, now, speed_limit):
        """Rate-limit motion targets before rollout; an explicit brake remains immediate."""
        measured = state[3:5]
        elapsed = self.dt
        anchor = measured
        published = self.last_published_base
        if published is not None and 0. <= now-published[0] <= 2.*self.dt:
            elapsed = min(self.dt, now-published[0])
            anchor = np.asarray(published[1])
        limits = self.limits
        half_track = .5*limits['track']
        previous = np.broadcast_to(anchor, (len(controls), 2))
        for k in range(self.H):
            target = controls[:, k, :2]
            stopped = np.all(target == 0., axis=1)
            # The same v/w and wheel speed bounds used in base_command().
            speed = np.maximum.reduce((np.ones(len(target)), abs(target[:,0])/limits['vmax'],
                abs(target[:,1])/limits['wmax'], abs(target[:,0]-half_track*target[:,1])/limits['wheel_v'],
                abs(target[:,0]+half_track*target[:,1])/limits['wheel_v']))
            change = target/speed[:,None]-previous
            dv, dw = change.T
            # Time each candidate would need to execute this step, using both wheels.
            duration = np.maximum.reduce((abs(dv)/limits['accel'], abs(dw)/limits['angular_accel'],
                abs(dv-half_track*dw)/limits['wheel_a'], abs(dv+half_track*dw)/limits['wheel_a']))
            target[:] = previous+change*np.minimum(1., elapsed/np.maximum(duration, 1.e-12))[:,None]
            if speed_limit is not None:
                target[:,0] = np.clip(target[:,0], -speed_limit, speed_limit)
            target[stopped] = 0.
            previous, elapsed = target, self.dt

    def evaluate(self, state, controls, reference, arm_reference, snapshot, now, tracking=None):
        controls = np.asarray(controls, dtype=float)
        # For obstacle steering these are owned candidate arrays. Shape in place
        # so the command selected and sent is exactly the one evaluated here.
        if tracking is not None and tracking.get('approach_speed_limit') is not None:
            speed = tracking['approach_speed_limit']
            controls[:,:,0] = np.clip(controls[:,:,0],-speed,speed)
        if tracking is not None and tracking.get('rolling_detour'):
            self.shape_detour_controls(controls, state, now, tracking.get('base_speed_limit'))
        K = len(controls)
        states = np.empty((K,self.H+1,17));states[:,0] = state
        # Integrate first, then batch all FK and distance queries. This avoids
        # repeating Python dispatch and temporary geometry at every sample.
        dense=[];z=states[:,0].copy();sample_dt=self.collision_dt
        horizon_samples = self.H*self.collision_substeps
        for k in range(self.H):
            # A delivered position target is held across all integration steps.
            target = self.position_target(z, controls[:,k]) if self.arm_position_servo else None
            for _ in range(self.collision_substeps):
                z=self.advance(z,controls[:,k],sample_dt,arm_target=target);dense.append(z)
            states[:,k+1]=z
        tail=[];z=states[:,-1].copy()
        tail_steps=np.full(K,40,dtype=int);stopped=np.zeros(K,dtype=bool)
        for j in range(40):
            z=(self.advance_position_brake(z,sample_dt) if self.arm_position_servo
               else self.advance(z,np.zeros((K,8)),sample_dt))
            tail.append(z)
            quiet=(np.max(np.abs(z[:,3:5]),axis=1)<.003)&(np.max(np.abs(z[:,11:17]),axis=1)<.003)
            tail_steps[quiet & ~stopped]=j+1;stopped|=quiet
            if np.all(stopped):break
        full=np.stack([states[:,0]]+dense+tail,axis=1)
        L=full.shape[1]
        # Include each candidate's first stopped sample. Longer tails of other
        # candidates are batch padding, not part of this candidate's prediction.
        checked=np.arange(L)[None,:]<=horizon_samples+tail_steps[:,None]
        flat=full[checked]
        times=np.broadcast_to(now+sample_dt*np.arange(L),(K,L))[checked]
        spheres,config=self.collision_geometry(flat)
        external,obstacle_cost=snapshot.query(spheres,times)
        external_rows=np.full((K,L),np.inf);external_rows[checked]=external
        self.last_external_gaps=np.min(external_rows,axis=1)
        # Compare stopped endpoints on the actual brake tail of each action.
        self.last_external_stop_gaps = external_rows[np.arange(K), np.minimum(horizon_samples+tail_steps,L-1)]
        configuration_rows=np.full((K,L),np.inf);configuration_rows[checked]=config
        all_gaps=np.full((K,L),np.inf);all_gaps[checked]=np.minimum(external,config)
        bounds=np.ones((K,L),dtype=bool)
        bounds[checked]=np.all((flat[:,5:11]>=self.qmin-1e-9)&(flat[:,5:11]<=self.qmax+1e-9),axis=1)
        # A clear but unfinished braking tail is not a valid stopping witness.
        valid=stopped & np.all((all_gaps>=0)&bounds,axis=1)
        gaps=np.min(all_gaps,axis=1)
        external_violation=(external_rows<0.) & checked
        self.last_evaluation_diagnostics={
            'configuration_gaps':np.min(configuration_rows,axis=1).tolist(),
            'bounds_valid':np.all(bounds,axis=1).tolist(),
            'braking_stopped':stopped.tolist(),
            'first_external_violation_s':[float(sample_dt*np.argmax(row)) if row.any() else None
                                          for row in external_violation],
            'braking_tail_s':(sample_dt*tail_steps).tolist(),
            'checked_duration_s':(sample_dt*(horizon_samples+tail_steps)).tolist(),
            'terminal_arm_delta':(states[:,-1,5:11]-state[5:11]).tolist(),
        }
        if tracking is not None and tracking.get('braked_prefix'):
            # Last row is the simultaneous brake from the very same initial state.
            evidence = self.braked_prefix_evidence(snapshot, now, sample_dt, checked,
                full, spheres, times, external_rows, configuration_rows, bounds, stopped)
            self.last_evaluation_diagnostics['braked_prefix'] = evidence
        if tracking is not None and 'parallel_corridor' in tracking:
            normal, side, edge = tracking['parallel_corridor']
            lateral = np.min(side*(spheres[:,:,:2]@normal)-spheres[:,:,3]-edge,axis=1)
            side_rows=np.full((K,L),np.inf)
            side_rows[checked]=lateral
            self.last_evaluation_diagnostics['parallel_clearance_m']=np.min(side_rows,axis=1).tolist()
        obstacle_rows=np.zeros((K,L));obstacle_rows[checked]=obstacle_cost
        z=states[:,1:]
        progress_axis = reference[-1,:2]-state[:2]
        progress_axis /= max(1e-9,np.linalg.norm(progress_axis))
        if tracking is None:
            near=np.min(np.sum((z[:,:,None,:2]-reference[None,None,:,:2])**2,axis=-1),axis=-1)
        else:
            targets = np.asarray(tracking['base_samples'])[1:]
            near = np.sum((z[:, :, :2]-targets[None, :, :2])**2, axis=-1)
            # Use the same pose objective when obstacles activate refinement.
            # Convert yaw error to metres with the existing recovery radius,
            # retaining the existing position-error weight below.
            yaw_error = wrap(targets[None, :, 2]-z[:, :, 2])
            yaw_error[:, targets[:, 5] <= tracking['yaw_hold_speed']] = 0.
            near += (tracking['resume_distance']*yaw_error)**2
        travel=(z[:,:,:2]-state[:2])@progress_axis
        side=(z[:,:,0]-state[0])*(-progress_axis[1])+(z[:,:,1]-state[1])*progress_axis[0]
        posture=np.mean(((z[:,:,5:11]-arm_reference)/(self.qmax-self.qmin))**2,axis=-1)
        initial=np.tile(np.r_[state[3:5],state[11:17]],(K,1))
        du=np.diff(np.concatenate([initial[:,None,:],controls],axis=1),axis=1)
        soft=obstacle_rows[:,1:1+horizon_samples].reshape((K,self.H,self.collision_substeps)).mean(axis=2)
        cost=self.dt*np.sum(soft+9.*near+2.5*side**2+.10*posture-.8*travel+.025*np.sum(du**2,axis=-1),axis=1)
        cost += 5.*np.linalg.norm(states[:,-1,:2]-reference[-1,:2],axis=1)-4.*((states[:,-1,:2]-state[:2])@progress_axis)
        return cost,valid,gaps,states

    def lease_brake_states(self,state,controls,lease=.25):
        """Predict the actual leased prefix followed by simultaneous braking.

        controls=None checks immediate zero targets from the measured state.
        The initial configuration is included. No endpoint teleport is used.
        """
        if not math.isfinite(lease) or lease < 0.:
            raise ValueError('finite nonnegative command lease required')
        z = state.copy(); states = [z.copy()]
        step = self.collision_dt
        zero = np.zeros(8)
        for j in range(70):
            # The driver holds only the first command until lease expiry.
            remaining = lease-j*step
            if controls is None or remaining <= 1e-12:
                z = self.advance(z, zero, step)
            elif remaining >= step-1e-12:
                z = self.advance(z, controls[0], step)
            else:
                z = self.advance(z, controls[0], remaining)
                z = self.advance(z, zero, step-remaining)
            states.append(z.copy())
            if ((j+1)*step >= lease-1e-12 and np.max(np.abs(z[3:5])) < .003
                    and np.max(np.abs(z[11:17])) < .003):
                return np.asarray(states)
        raise ValueError('braking did not settle within prediction budget')

    def position_lease_brake_states(self, state, control, lease=.30):
        """Hold one position target through the lease, then brake without return.

        Samples include the initial state and each collision check. A lease
        boundary inside a sample is integrated separately without extending it.
        Passing control=None predicts immediate braking from the measured state.
        """
        if not self.arm_position_servo or not math.isfinite(lease) or lease < 0:
            raise ValueError('position servo and finite nonnegative lease required')
        z = np.asarray(state).copy(); states = [z.copy()]
        step = self.collision_dt
        target = None if control is None else self.position_target(z, control)
        for j in range(70):
            hold = min(step, max(0., lease-j*step)) if control is not None else 0.
            if hold > 1e-12:
                z = self.advance(z, control, hold, arm_target=target)
            if step-hold > 1e-12:
                z = self.advance_position_brake(z, step-hold)
            states.append(z.copy())
            if ((j+1)*step >= lease-1e-12 and np.max(np.abs(z[3:5])) < .003
                    and np.max(np.abs(z[11:17])) < .003):
                return np.asarray(states)
        raise ValueError('position-servo braking did not settle within prediction budget')

    def lease_brake(self,state,controls,snapshot,now,lease=.25):
        a=self.lease_brake_states(state,controls,lease)
        spheres=self.spheres(a)
        gaps,_=snapshot.query(spheres,now+self.collision_dt*np.arange(len(a)))
        gaps=np.minimum(gaps,self.configuration_gap(spheres,a[:,5:11]))
        bounds=np.all((a[:,5:11]>=self.qmin-1e-9)&(a[:,5:11]<=self.qmax+1e-9))
        return bool(np.all(gaps>=0) and bounds),float(np.min(gaps))

    def parallel_pass(self,state,reference,arm_reference,snapshot,now,tracking,forwards,stop,
                      body,matched,axis,normal,side,track):
        # Once the measured obstacle and robot overlap longitudinally, a
        # parallel path can maintain its lateral margin without increasing it.
        cell=snapshot.header[11]
        along=(matched-state[:2])@axis
        footprint=(body[:,:2]-state[:2])@axis
        if (along.min()>np.max(footprint+body[:,3])+cell or
                along.max()<np.min(footprint-body[:,3])-cell):
            return None
        edge=np.max(side*(matched@normal))
        measured=np.min(side*(body[:,:2]@normal)-body[:,3])-edge
        if measured<3.*cell:
            return None
        # Reuse both already generated same-side headings: on some approaches
        # straightening the chassis would sweep the rear toward the person.
        # Try both at yielding speed before trying either at its native limit.
        slow=forwards.copy()
        slow[:,:,0]*=.4
        controls=np.concatenate((slow,forwards,stop[None]))
        corridor=dict(tracking,parallel_corridor=(normal,side,edge))
        _,valid,minimum,states=self.evaluate(state,controls,reference,arm_reference,snapshot,now,corridor)
        gaps=self.last_external_gaps.copy()
        lateral=np.asarray(self.last_evaluation_diagnostics['parallel_clearance_m'])
        advance=(states[:-1,-1,:2]-state[:2])@axis
        choices=np.flatnonzero(valid[:-1] & valid[-1] & (advance>cell)
                               & (gaps[:-1]>=max(.5*cell,gaps[-1]-.1*cell))
                               & (lateral[:-1]>=max(3.*cell,lateral[-1]-.1*cell)))
        if not len(choices):
            self.record_checked_pass(states[:-1])
            return None
        static=replace(snapshot,groups=[],track_ids=())
        self.evaluate(state,controls[choices],reference,arm_reference,static,now,tracking)
        static_gaps=self.last_external_gaps.copy()
        strict=replace(snapshot,hold_obstacle_endpoint_in_preview=False)
        for j,i in enumerate(choices):
            if static_gaps[j]<3.*cell:
                continue
            lease=(self.position_lease_brake_states(state,controls[i,0],lease=.30) if self.arm_position_servo
                   else self.lease_brake_states(state,controls[i],lease=.30))
            brake,_=strict.query(self.spheres(lease),now+self.collision_dt*np.arange(len(lease)))
            if np.min(brake)>=3.*cell:
                self.record_checked_pass(states[:-1], i, choices[j+1:])
                return controls[i],states[i],float(minimum[i]),dict(profile='cautious_alongside',
                    pass_gap_comparison='parallel_corridor',track_id=track,cautious_gap_m=float(gaps[i]),
                    stop_gap_m=float(gaps[-1]),static_gap_m=float(static_gaps[j]),lease_gap_m=float(np.min(brake)),
                    side_gap_m=float(lateral[i]),parked_side_gap_m=float(lateral[-1]),advance_m=float(advance[i]),
                    side_profile='parallel' if i%len(forwards)==0 else 'outward')
        self.record_checked_pass(states[:-1])
        return None

    def final_gear_rejoin(self, state, reference, arm_reference, snapshot, now, tracking, center,
                          body, matched, track, measured_side, parked_gap, parked_end):
        """Compare two low speeds on the same measured line to this gear's true goal."""
        goal = tracking.get('final_gear_goal')
        if goal is None:
            return None
        cell = snapshot.header[11]
        delta = goal-state[:2]
        distance = np.linalg.norm(delta)
        axis = delta/distance
        normal = np.array([-axis[1],axis[0]])
        footprint = body[:,:2]-state[:2]
        points = matched-state[:2]
        along, lateral = points@axis, points@normal
        body_lateral = footprint@normal
        gap = (np.min(body_lateral-body[:,3])-lateral.max() if measured_side>0 else
               lateral.min()-np.max(body_lateral+body[:,3]))
        # The complete observed obstacle must already lie lateral to the
        # direct corridor. Its trailing edge is already abreast of our center
        # and at least half its measured longitudinal extent is behind our nose.
        if (gap < 3.*cell or along.min() > cell
                or .5*(along.min()+along.max()) > np.max(footprint@axis+body[:,3])
                or np.min(np.linalg.norm(matched-goal,axis=1)) < np.min(np.linalg.norm(points,axis=1))):
            return None
        gear = tracking['gear']
        geometry = tracking['detour_geometry']
        limit = tracking.get('base_speed_limit')
        limit = self.limits['vmax'] if limit is None else min(limit,self.limits['vmax'])
        controls = np.repeat(center[:1],2,axis=0)
        z = np.repeat(state[None],2,axis=0)
        for step in range(self.H):
            delta = goal-z[:,:2]
            remaining = np.linalg.norm(delta,axis=1)
            yaw = np.arctan2(gear*delta[:,1],gear*delta[:,0])
            error = wrap(yaw-z[:,2])
            cruise = min(limit,abs(geometry[step+1,3]))
            controls[:,step,0] = gear*np.array([.4,.25])*np.minimum(cruise,.8*remaining)*np.maximum(0.,np.cos(error))
            controls[:,step,1] = np.clip(2.*error,-self.limits['wmax'],self.limits['wmax'])
            controls[remaining <= tracking['resume_distance'],step,:2] = 0.
            z = self.advance(z,controls[:,step])
        _,valid,minimum,states = self.evaluate(state,controls,reference,arm_reference,snapshot,now,tracking)
        gaps, ends = self.last_external_gaps.copy(), self.last_external_stop_gaps.copy()
        advance = distance-np.linalg.norm(states[:,-1,:2]-goal,axis=1)
        # The entire swept preview including full stop must preserve at least
        # the clearance of parking, and finish farther from the obstacle.
        choices = np.flatnonzero(valid & (gaps >= max(.5*cell,parked_gap))
                                  & (ends >= parked_end+.03*cell) & (advance >= cell))
        if not len(choices):
            self.record_checked_pass(states)
            return None
        static = replace(snapshot,groups=[],track_ids=())
        self.evaluate(state,controls[choices],reference,arm_reference,static,now,tracking)
        static_gaps = self.last_external_gaps.copy()
        strict = replace(snapshot,hold_obstacle_endpoint_in_preview=False)
        for ii,i in enumerate(choices):
            if static_gaps[ii] < 3.*cell:
                continue
            lease = (self.position_lease_brake_states(state,controls[i,0],lease=.30) if self.arm_position_servo
                     else self.lease_brake_states(state,controls[i],lease=.30))
            brake,_ = strict.query(self.spheres(lease),now+self.collision_dt*np.arange(len(lease)))
            if np.min(brake) >= 3.*cell:
                self.record_checked_pass(states, i, choices[ii+1:])
                return controls[i],states[i],float(minimum[i]),dict(profile='final_gear_rejoin',track_id=track,
                    goal_xy=goal.tolist(),cautious_gap_m=float(gaps[i]),stop_gap_m=float(parked_gap),
                    terminal_gap_m=float(ends[i]),static_gap_m=float(static_gaps[ii]),
                    lease_gap_m=float(np.min(brake)),goal_advance_m=float(advance[i]))
        self.record_checked_pass(states)
        return None

    def note_delivered_arc(self, search, state, now):
        # Called only after the final lease/brake check and actual publication.
        # A speculative or late solution must not advance this history.
        key = (self._tracking_key, search['track_id'], search['side_sign'])
        old = self._delivered_arc
        anchor, since = state[:2].copy(), now
        if (old is not None and old['key'] == key
                and 0. <= now-old['stamp'] <= search['scan_timeout_s']):
            outward = (state[:2]-old['anchor']) @ np.asarray(search['side_normal'])
            if outward < .5*search['cell_m']:
                anchor, since = old['anchor'], old['since']
        self._delivered_arc = dict(key=key, template=search['arc_template'],
                                   stamp=now, anchor=anchor, since=since)

    def keep_progressing_arc(self, best, sides, controls, states, score, axis, normal,
                             side, state, snapshot, track, tracking, now):
        old = self._delivered_arc
        cell = snapshot.header[11]
        if (not old or old['key'] != (tracking['identity'], track, side)
                or not 0. <= now-old['stamp'] <= snapshot.header[15] or best >= 7):
            return best
        # Rank only candidates that have already passed the full-body and stop
        # checks on this scan. Bypass a stopped first step after repeated turns
        # with no measured outward motion, if a real moving alternative exists.
        delta = states[sides,-1,:2]-state[:2]
        if (abs(controls[best,0,0]) < .01
                and now-old['since'] >= max(2.*snapshot.header[15], 2.*self.dt)
                and (state[:2]-old['anchor']) @ (side*normal) < .5*cell):
            moving = sides[(np.abs(controls[sides,0,0]) >= .02)
                           & (side*(delta@normal) >= .5*cell) & (delta@axis >= cell)
                           & (self.last_external_gaps[sides] >= cell)]
            if len(moving):
                return int(moving[np.argmin(score[moving])])
        prior = old['template']
        if prior not in sides or prior >= 7:
            return best
        # A roomy normal arc may advance even if the slower arc ends a little
        # farther from the obstacle. Compare only this side's admissible rows.
        if prior in (3, 4, 5, 6):
            normal_rows = sides[(sides <= 2) & (self.last_external_gaps[sides] >= 2.*cell)
                                & (np.abs(controls[sides,0,0]) >= .01)
                                & ((states[sides,-1,:2]-states[prior,-1,:2]) @ axis >= cell)]
            if len(normal_rows):
                return int(normal_rows[0])
        if prior == best:
            return best
        # A different curve on the same side must buy at least a cell of
        # clearance or of forward travel without sacrificing swept clearance.
        clearance_gain = self.last_external_gaps[best]-self.last_external_gaps[prior]
        forward_gain = (states[best,-1,:2]-states[prior,-1,:2]) @ axis
        if clearance_gain >= cell or (clearance_gain >= 0. and forward_gain >= cell):
            return best
        return prior

    def short_obstruction_arc(self, state, reference, arm_reference, snapshot, now,
                              tracking, controls, signs, axis, normal, continuing):
        # Offer a finite translation followed by an explicit stop. Check the
        # parked robot through the *same* complete preview and braking tail.
        # Only revisit shapes whose first external violation was beyond the
        # movement prefix: shortening cannot undo an immediate collision.
        remaining = snapshot.header[16]-max(0., now-snapshot.header[18])
        steps = min(self.H-1, int(remaining/(2.*self.dt)))
        if steps < 1:
            return None
        first = self.last_evaluation_diagnostics['first_external_violation_s']
        indices = [i for i in (1, 2) if first[i] is not None and first[i] > steps*self.dt
                   and abs(controls[i,0,0]) >= .02]
        if not indices:
            return None
        short = controls[indices].copy()
        short[:,steps:] = 0.
        prior = self.last_external_gaps, self.last_external_stop_gaps, self.last_evaluation_diagnostics
        cost, valid, minimum, states = self.evaluate(
            state, short, reference, arm_reference, snapshot, now, tracking=tracking)
        gaps = self.last_external_gaps
        self.last_external_gaps, self.last_external_stop_gaps, self.last_evaluation_diagnostics = prior
        delta = states[:,-1,:2]-state[:2]
        side = signs[np.asarray(indices)-1]
        cell = snapshot.header[11]
        eligible = valid & (gaps >= .5*cell) & (delta@axis >= .5*cell) & (side*(delta@normal) > 0.)
        self.record_visual_rollouts(states, eligible)
        viable = np.flatnonzero(eligible)
        if not len(viable):
            return None
        if continuing is not None:
            cost = cost+12.*cell*(side != continuing)
        i = viable[np.argmin(cost[viable])]
        return (short[i], states[i]), dict(short_valid=valid.tolist(),
            short_external_gaps_m=gaps.tolist(), short_move_s=steps*self.dt,
            first_step_template=int(indices[i]), short_min_gap=float(minimum[i]))

    @staticmethod
    def braked_prefix_evidence(snapshot, now, sample_dt, checked, states, spheres, times,
                               external_rows, configuration_rows, bounds, stopped):
        h = snapshot.header
        forecast_end = h[18] + h[16]
        near = now + sample_dt*np.arange(checked.shape[1]) <= forecast_end+1.e-6
        last_near = int(np.flatnonzero(near)[-1])
        # The robot must have completed its explicit brake before the measured
        # prediction expires; check every part of the candidate, including arm.
        rest = ((np.max(np.abs(states[:,:,3:5]), axis=-1) < .003)
                & (np.max(np.abs(states[:,:,11:]), axis=-1) < .003))
        at_rest = np.all(rest[:,last_near:] | ~checked[:,last_near:], axis=1)
        near_gap = np.min(external_rows[:,near], axis=1)
        strict = stopped & at_rest & bounds.all(axis=1) & (configuration_rows.min(axis=1)>=0)
        far = checked & ~near
        # A moving person can approach even a parked machine. At every far
        # sample with a predicted overlap the chosen resting pose must improve
        # on immediate braking. The full original uncertainty stays in this
        # comparison. The zero-control row has already stopped; its field value
        # is needed up to the end of the compared rows, beyond its own tail.
        stop_rows = external_rows[-1].copy()
        last_stop = np.flatnonzero(checked[-1])[-1]
        if last_stop+1 < len(stop_rows):
            far_t = now+sample_dt*np.arange(last_stop+1,len(stop_rows))
            brake = np.broadcast_to(spheres[-1], (len(far_t),)+spheres.shape[1:])
            stop_rows[last_stop+1:] = snapshot.query(brake,far_t)[0]
        compared = far & (external_rows<0.)
        difference = np.full(external_rows.shape, np.inf)
        np.subtract(external_rows, stop_rows[None,:], out=difference, where=compared)
        gain = difference.min(axis=1)
        safe = strict & (near_gap>=.5*h[11]) & (gain>=.25*h[11])
        # Verify measured motion continuing beyond 1.5 s AND the surface
        # held at its last trusted position. These two absolute checks retain
        # the full 1.5-s margin and the static map throughout the brake/hold.
        absolute = near_gap.copy()
        selected = np.flatnonzero(safe[:-1])
        if len(selected):
            far_query = np.zeros_like(checked)
            far_query[selected] = far[selected]
            rows = np.broadcast_to(np.arange(len(checked))[:,None], checked.shape)[far_query]
            mask = far_query[checked]
            header = h.copy()
            header[25] += h[26]*h[16] + .5*h[27]*h[16]**2
            header[26:28] = 0.
            header[16] = max(h[16],float(times.max()-h[18]))
            continuing = replace(snapshot,header=header,hold_obstacle_endpoint_in_preview=False)
            future_t = times[mask]
            far_spheres = spheres[mask]
            held = snapshot.query(far_spheres,np.minimum(future_t,forecast_end))[0]
            moving = continuing.query(far_spheres,future_t)[0]
            np.minimum.at(absolute,rows,np.minimum(held,moving))
        return dict(allowed=(safe & (absolute>=.5*h[11])).tolist(),
                    absolute_gap_m=absolute.tolist(), full_preview_gap_m=external_rows.min(axis=1).tolist(),
                    parked_advantage_m=[float(v) if np.isfinite(v) else None for v in gain])

    def braked_progress_arc(self,state,reference,arm_reference,snapshot,now,tracking,controls,
                            signs,axis,normal,pass_side,first_violation):
        # Fallback only after every long escape and retreat in this batch failed.
        if (not isinstance(snapshot,Snapshot) or not snapshot.hold_obstacle_endpoint_in_preview
                or len(snapshot.groups)!=1 or not np.any(snapshot.groups[0][0])):
            return None
        h = snapshot.header
        remaining = h[18]+h[16]-now
        steps = min(self.H-1,int(remaining/(2.*self.dt)))
        if steps < 1 or remaining >= self.H*self.dt:
            return None
        choices = [i for i in range(1,7) if first_violation[i] is not None
                   and first_violation[i]>remaining and (not pass_side or signs[i-1]==pass_side)]
        if not choices:
            return None
        short = controls[choices+[-1]].copy()
        short[:,steps:] = 0.
        cost, _, _, paths = self.evaluate(state,short,reference,arm_reference,snapshot,now,
                                          tracking=dict(tracking,braked_prefix=True))
        evidence = self.last_evaluation_diagnostics['braked_prefix']
        delta = paths[:-1,-1,:2]-state[:2]
        sides = signs[np.asarray(choices)-1]
        outward = sides*(delta@normal)
        forward = delta@axis
        cell = h[11]
        allowed = np.asarray(evidence['allowed'][:-1]) & (tracking['gear']*short[:-1,0,0] > 0.)
        allowed &= (outward>0.) & (forward>=0.) & (np.maximum(outward,forward)>=.5*cell)
        self.record_visual_rollouts(paths[:-1],allowed)
        options = np.flatnonzero(allowed)
        if not len(options):
            return None
        cost = cost[:-1] - 12.*np.minimum(evidence['absolute_gap_m'][:-1],.25)
        best = options[np.argmin(cost[options])]
        template = choices[best]
        side = signs[template-1]
        self.previous = short[best].copy()
        return (short[best],paths[best]), dict(profile='braked_progress', first_step_template=template,
            side_sign=float(side), braked_move_s=steps*self.dt, braked_templates=choices,
            braked_valid=allowed.tolist(), forecast_comparison=evidence,
            selected_absolute_gap_m=float(evidence['absolute_gap_m'][best]),
            selected_min_gap_m=float(min(evidence['absolute_gap_m'][best],
                self.last_evaluation_diagnostics['configuration_gaps'][best])))

    def unconfirmed_approach(self, state, snapshot, now, tracking):
        # Compare successive occupancy fields at identical world positions.
        # Coherent newly occupied heights near the front are only a speed
        # advisory. The tracker remains the source of obstacle identity/velocity.
        active = isinstance(snapshot,Snapshot) and snapshot.fresh(now) and snapshot.header[28] == 1
        if (not active or snapshot.groups or tracking['gear']*state[3] < .08
                or abs(state[4]) > .5*self.limits['wmax']):
            self._approach_observation = None
            self._approach_until = -np.inf
            return False
        h = snapshot.header
        stamp = h[3]
        old = self._approach_observation
        key = (tracking['identity'],tracking['gear'])
        if (old is None or old[0]!=key or not 0. <= stamp-old[1].header[3] <= h[15]
                or snapshot.observation_series is not old[1].observation_series
                or h[11]!=old[1].header[11] or h[2]<old[1].header[2] or h[14]<old[1].header[14]
                or np.any(h[29:32]<old[1].header[29:32])):
            self._approach_observation = (key,snapshot)
            self._approach_until = -np.inf
            return False
        previous = old[1]
        # Crops may slide on one world-aligned lattice. Reanchor on a different
        # lattice or vertical extent; out-of-crop old samples cannot add evidence.
        grid_shift = (h[8:11]-previous.header[8:11])/h[11]
        if h[7]!=previous.header[7] or not np.allclose(grid_shift,np.rint(grid_shift),rtol=0.,atol=1.e-6):
            self._approach_observation = (key,snapshot)
            self._approach_until = -np.inf
            return False
        elapsed = stamp-previous.header[3]
        if elapsed < self.dt-1.e-6:
            return bool(now <= self._approach_until)
        if elapsed >= .5*h[15]:
            self._approach_observation = (key,snapshot)
        cell = h[11]
        gear = tracking['gear']
        fixed = self.model.fixed_spheres
        front = np.max(gear*fixed[:,0]+fixed[:,3])
        width = np.max(np.abs(fixed[:,1])+fixed[:,3])
        # Inspect the front of the current gear, out to the distance the vehicle
        # and an approaching return may cover in the controller preview.
        speed = self.limits['vmax']
        approach = h[26]
        forward = np.arange(front,front+(speed+approach)*self.H*self.dt,2.*cell)
        side = np.arange(-width-approach*h[16]-2.*cell,width+approach*h[16]+2.*cell,2.*cell)
        z = cell*np.array([3.5,6.5,9.5,12.5,15.5])
        if not len(forward) or not len(side):
            return False
        c, s = np.cos(state[2]), np.sin(state[2])
        x,y = np.meshgrid(gear*forward,side,indexing='ij')
        points = np.empty(x.shape+(len(z),3))
        points[:,:,:,0] = state[0]+(c*x-s*y)[:,:,None]
        points[:,:,:,1] = state[1]+(s*x+c*y)[:,:,None]
        points[:,:,:,2] = z
        def field_distances(field):
            xyz=(points-field.header[8:11])/field.header[11]-.5
            return map_coordinates(field.distance,np.moveaxis(xyz,-1,0),order=1,
                                   prefilter=False,mode='constant',cval=np.inf)
        old_d = field_distances(previous)
        new_d = field_distances(snapshot)
        # Multiple heights and nearby columns support a surface. Require a
        # prior, nearby visible return and actual inward advance in the common
        # world frame. Rays that have simply revealed a distant wall are weak.
        old_occ = np.count_nonzero(old_d<=cell,axis=2)>=2
        new_occ = np.count_nonzero(new_d<=cell,axis=2)>=2
        novel = np.count_nonzero((new_d<=cell)&np.isfinite(old_d)&(old_d>=new_d+cell),axis=2)>=2
        distance = np.hypot(x,y)
        for flank in (y>=0.,y<0.):
            before = old_occ & flank
            after = new_occ & novel & flank
            if not np.any(before) or not np.any(after):
                continue
            nearest = np.unravel_index(np.argmin(np.where(after,distance,np.inf)),x.shape)
            close = np.hypot(x-x[nearest], y-y[nearest]) <= max(3.*cell,elapsed)
            if (np.any(before & close) and np.count_nonzero(new_occ & close)>=2
                    and distance[nearest]+cell <= distance[before & close].min()):
                self._approach_until = stamp+h[15]
                break
        return bool(now <= self._approach_until)

    def unsupported_lateral_motion(self, key, stamp, velocity, tree, normal, timeout, cell):
        """Check a reported lateral shift against both visible edges for side ranking only."""
        recent = self._track_surfaces
        if recent and (key != recent[-1][0] or stamp < recent[-1][1]
                       or stamp-recent[-1][1] > .5*timeout+1.e-6):
            recent.clear()
        if not recent or stamp > recent[-1][1]:
            # Keep the measured surface only, never the ESDF or previous snapshots.
            recent[:] = [row for row in recent[-4:] if stamp-row[1] <= timeout]
            recent.append((key,stamp,velocity,tree))
        if len(recent) < 3:
            return False
        # The velocity change across these distinct scans must imply at least
        # half a cell of travel. Do not extrapolate through an actual reversal.
        prior, current = recent[-2:]
        v = current[2] @ normal
        dt = stamp-prior[1]
        if v*(prior[2] @ normal) < 0. or abs(v)*(stamp-recent[0][1]) < cell:
            return False
        if .5*abs((current[2]+prior[2]) @ normal)*dt < .5*cell:
            return False
        edges = []
        for _,_,_,surface in recent:
            points = surface.data
            if len(points) < 12 or surface.maxes[2]-surface.mins[2] < 4.*cell:
                return False
            lateral = points[:,:2] @ normal
            low, high = lateral.min(), lateral.max()
            if (high-low < 4.*cell or np.count_nonzero(lateral <= low+cell) < 3
                    or np.count_nonzero(lateral >= high-cell) < 3):
                return False
            edges.append((low,high))
        # A missing face or deforming footprint cannot establish a contradiction.
        # Both well-supported boundaries must have remained in the same half-cell.
        return bool(np.max(np.ptp(edges,axis=0)) <= .5*cell)

    def outward_map_clearance(self, poses, directions, snapshot):
        """Rank passing arcs by map clearance on the side facing away from the target."""
        cell = snapshot.header[11]
        fixed = self.model.fixed_spheres
        world = np.empty(poses.shape[:-1]+(len(fixed),3))
        c, s = np.cos(poses[:,:,2,None]), np.sin(poses[:,:,2,None])
        world[...,0] = poses[:,:,0,None]+c*fixed[:,0]-s*fixed[:,1]
        world[...,1] = poses[:,:,1,None]+s*fixed[:,0]+c*fixed[:,1]
        world[...,2] = fixed[:,2]
        across = np.sum((world[...,:2]-poses[:,:,None,:2])*directions[:,None,None,:],axis=-1)+fixed[:,3]
        exposed = across >= np.max(across,axis=-1,keepdims=True)-2.*cell
        # Probe one cell outboard of each exposed chassis sphere. Keep the full
        # original swept-body and braking checks for every action separately.
        world[...,:2] += cell*directions[:,None,None,:]
        coords = (world[exposed]-snapshot.header[8:11])/cell-.5
        inside = np.all((coords>=0.) & (coords<np.asarray(snapshot.distance.shape)-1),axis=1)
        distances = map_coordinates(snapshot.distance,coords.T,order=1,prefilter=False,mode='nearest')
        margins = np.full(exposed.shape,np.inf)
        # The probe offset equals the grid margin of the fixed chassis model.
        margins[exposed] = np.where(inside,distances,-cell)-np.broadcast_to(fixed[:,3],exposed.shape)[exposed]
        return np.min(margins,axis=(1,2))

    def obstruction_arcs(self, state, reference, arm_reference, snapshot, now, tracking):
        """Compare straight/left/right on the same fresh base obstruction and arm reference."""
        samples = tracking['base_samples']
        gear = tracking['gear']
        hit = np.asarray(tracking['base_obstruction'], dtype=float)
        motion = samples[-1,:2]-samples[0,:2]
        travel = np.linalg.norm(motion)
        limit = tracking.get('base_speed_limit')
        geometric = tracking.get('detour_geometry')
        paused = travel < max(1e-6, tracking['resume_distance'])
        if paused and geometric is not None:
            motion = geometric[-1,:2]-geometric[0,:2]
            travel = np.linalg.norm(motion)
        if travel < max(1e-6, tracking['resume_distance']) or (limit is not None and limit <= .001):
            return None, {}  # No remaining travel in this gear, or a commanded stop.
        axis = motion/travel
        normal = np.array([-axis[1], axis[0]])
        if np.dot(hit-state[:2], axis) <= 0.:
            return None, {}
        fixed = self.model.fixed_spheres
        radius = np.max(np.linalg.norm(fixed[:,:2],axis=1)+fixed[:,3])
        width = radius + snapshot.header[11] + .08
        # Reach the lateral margin before the front of the body reaches the
        # voxel. A waypoint abreast of it steers a point robot, not this base.
        lead = min(radius, .5*np.dot(hit-state[:2],axis))
        signs = np.array([1.,-1.,1.,-1.])
        waypoints = hit - lead*axis + signs[:,None]*width*normal
        track = tracking.get('local_track_id', tracking.get('clearance_track_id'))
        groups = getattr(snapshot, 'groups', [])
        # Include the measured person's width and the trusted prediction
        # margin when proposing an outer turn. Every trajectory, including
        # intermediate rotations, still uses full 3-D collision checking.
        matched = None
        pass_side = 0.
        desired_miss = width
        if (geometric is not None and groups and snapshot.header[28] == 1
                and snapshot.header[19] == 1 and snapshot.fresh(now)):
            nearest = 3.*snapshot.header[11]
            for ident, (velocity, tree) in zip(getattr(snapshot, 'track_ids', ()), groups):
                if ident <= 0 or (track is not None and ident != track):
                    continue
                distance = np.min(np.linalg.norm(tree.data[:, :2]-hit, axis=1))
                if distance <= nearest:
                    nearest, matched, match_id = distance, tree.data[:, :2], int(ident)
                    obstacle_velocity = np.asarray(velocity)[:2]
                    matched_tree = tree
        if matched is not None:
            track = match_id
            h = snapshot.header
            unsupported_motion = self.unsupported_lateral_motion(
                (tracking['identity'],track),float(h[18]),obstacle_velocity,matched_tree,normal,h[15],h[11])
            # Nominated hits are measured points used again at publication.
            # Aim steering at their predicted location at closest approach to
            # this gear's remaining, time-sampled route, within the trusted window.
            tracking = dict(tracking, rolling_detour=True)
            age = np.clip(now-h[18]+self.dt*np.arange(len(geometric)), 0., h[16])
            projected = hit+age[:,None]*obstacle_velocity
            native_xy = state[:2]+geometric[:,:2]-geometric[0,:2]
            encounter_index = np.argmin(np.linalg.norm(projected-native_xy,axis=1))
            encounter = projected[encounter_index]
            waypoints += encounter-hit
            # An obstacle already drifting off the route can make the nearest
            # side pass nearly straight. Do not aim a nominal left template
            # to the right of the vehicle (or vice versa) following that drift.
            needed = signs*((waypoints-state[:2]) @ normal)
            waypoints += (signs*np.maximum(0.,h[11]-needed))[:,None]*normal
            # Size the *proposal* for the complete preview. A standing track
            # can lose its stationary classification as another surface comes
            # into view. Avoid driving into that future lack of brake room.
            horizon = self.H*self.dt
            margin = h[25]+h[26]*horizon+.5*h[27]*horizon**2
            body = self.spheres(state[None])[0]
            reach = np.max(np.linalg.norm(body[:,:2]-state[:2],axis=1)+body[:,3])
            lateral = (matched-hit) @ normal
            encounter_lateral = lateral+(encounter-native_xy[encounter_index]) @ normal
            route_excursion = np.maximum(0., [reach+margin+encounter_lateral.max(),
                                               reach+margin-encounter_lateral.min()])
            signs = np.r_[signs, 1., -1.]
            outer_width = reach+h[11]+margin
            outer_offset = np.array([lateral.max()+outer_width, lateral.min()-outer_width])
            outer_lead = reach+margin
            # Rank the miss from the nominated point using the observed footprint.
            # Forecast growth already participates in each swept/braking check.
            desired_miss = reach + h[11] + .5*np.ptp(lateral)
            # The complete measured robot must already be on one side of the
            # obstacle before proposing to pass it at the current offset.
            robot_y = (body[:,:2]-hit) @ normal
            left_gap = np.min(robot_y-body[:,3])-lateral.max()
            right_gap = lateral.min()-np.max(robot_y+body[:,3])
            if max(left_gap, right_gap) > h[11]:
                pass_side = 1. if left_gap > right_gap else -1.
                signs = np.r_[signs, pass_side, pass_side]
        else:
            self._track_surfaces = []
        center, _ = self.proposals(state, reference, arm_reference, [(1.,0.)],
                                   tracking=tracking, reference_arm_only=True)
        # Compare the two sides at normal and yielding speed in one batch.
        # A checked stop is also available if a near crossing closes both sides.
        side_count = len(signs)
        u = np.repeat(center[:1], side_count+2, axis=0)
        u[-1] = 0.
        if limit is not None:
            u[:,:,0] = np.clip(u[:,:,0], -limit, limit)
        z = np.repeat(state[None], side_count, axis=0)
        cruise_speeds = np.empty((6,self.H)) if matched is not None else None
        published = self.last_published_base if matched is not None else None
        recent_turn = published is not None and 0. <= now-published[0] <= 2.*self.dt
        for k in range(self.H):
            delta = waypoints-z[:4,:2]
            past = delta@axis <= 0.
            direction = np.where(past[:,None], axis, delta)
            if matched is not None:
                ahead = (encounter-z[4:6,:2]) @ axis
                lateral = (encounter-z[4:6,:2]) @ normal + outer_offset
                # Keep an outward target within about 55 degrees of the travel axis,
                # including reverse gear and either side of the obstacle.
                forward = np.maximum(np.maximum(.08, ahead-outer_lead), .70*np.abs(lateral))
                outer_direction = forward[:,None]*axis + lateral[:,None]*normal
                direction = np.vstack((direction, outer_direction))
                if pass_side:
                    direction = np.vstack((direction, axis, axis+.2*pass_side*normal))
            error = wrap(np.arctan2(gear*direction[:,1], gear*direction[:,0])-z[:,2])
            if paused:
                # Only the side proposals may leave a frozen tracking pose.
                # Their forward profile comes from this native gear's curve.
                speed = min(abs(geometric[k+1,3]), self.limits['vmax'])
                u[1:5,k,0] = gear*(speed if limit is None else min(speed, limit))
            u[1:5,k,0] *= np.array([.9,.9,.5,.5])*np.maximum(0., np.cos(error[:4]))
            if matched is not None:
                cruise = min(self.limits['vmax'], abs(geometric[k+1,3]))
                side_cap = cruise if limit is None else min(cruise, max(limit, self.SIDE_CRUISE_MPS))
                alignment = np.maximum(0., np.cos(error[:6]))
                fresh_fraction = max(0., 1. - k*self.dt / max(self.dt, h[15]))
                cruise_speeds[:2,k] = gear*.95*side_cap*alignment[:2]
                cruise_speeds[2:4,k] = gear*min(.72*side_cap, .12)
                cruise_speeds[4:,k] = gear*side_cap*(.60+.22*fresh_fraction)*alignment[4:]
                if limit is not None:
                    cruise = min(cruise, limit)
                # Preserve the cautious templates when the faster sweep runs
                # out of clearance, including beyond the end of this scan.
                u[3:5,k,0] = gear*min(.5*cruise, .07)
                u[5:7,k,0] = gear*cruise*(.15+.35*fresh_fraction)*alignment[4:]**4
                if pass_side:
                    u[7:9,k,0] = gear*cruise*np.maximum(0.,np.cos(error[6:]))
            u[1:-1,k,1] = np.clip(2.*error,-self.limits['wmax'],self.limits['wmax'])
            if matched is not None:
                cap = .8*self.limits['wmax']
                u[3:5,k,1] = np.clip(u[3:5,k,1],-cap,cap)
                if k == 0 and recent_turn:
                    # Let a clear turn start promptly. Only a demand to reverse
                    # the last delivered steer has to unwind it first.
                    last_w = published[1][1]
                    reversing = u[1:7,k,1]*last_w < 0.
                    elapsed = min(self.dt, now-published[0])
                    change = min(self.limits['angular_accel'], 2.*self.limits['wmax'])*elapsed
                    turn = u[1:7,k,1]
                    turn[reversing] = np.clip(turn[reversing], last_w-change, last_w+change)
            z = self.advance(z,u[1:-1,k])
        cost, valid, gap, states = self.evaluate(state,u,reference,arm_reference,snapshot,now,tracking=tracking)
        forward_violations = getattr(self, 'last_evaluation_diagnostics', {}).get(
            'first_external_violation_s', [None]*len(u))
        self.record_visual_rollouts(states,valid,reset=True)
        # Rank clearance of the *known point* beyond the finite rollout using a
        # tangent, never as a collision certificate. Acceptance above includes
        # every sphere on the actual rollout and its braking tail.
        end = states[:,-1]
        headings = gear*np.stack((np.cos(end[:,2]),np.sin(end[:,2])),axis=1)
        rank_hit = hit if matched is None else encounter
        delta = rank_hit-end[:,:2]
        extrap = np.maximum(0.,np.sum(delta*headings,axis=1))
        miss = np.minimum(np.linalg.norm(delta-extrap[:,None]*headings,axis=1),
                          np.min(np.linalg.norm(states[:,:,:2]-rank_hit,axis=2),axis=1))
        d = dict(hit_xy=hit.tolist(), valid=valid.tolist(), projected_miss_m=miss.tolist())
        if 'local_track_id' in tracking:
            d['local_track_id'] = tracking['local_track_id']
        advance = (end[1:-1,:2]-state[:2])@axis
        progress = advance > .02
        if matched is not None:
            # A wide turn can initially make only lateral or angular progress.
            # Require movement towards its proposed side or a measurable
            # heading improvement versus the current measured pose.
            gain_y = ((end[5:7,:2]-state[:2])@normal)*signs[4:6]
            gain_heading = (headings[5:7]@normal -
                            gear*np.array([np.cos(state[2]),np.sin(state[2])])@normal)*signs[4:6]
            progress[4:6] |= (gain_y > .02) | (gain_heading > .08)
            d['track_id'] = track
            d['encounter_xy'] = encounter.tolist()
            d['encounter_age_s'] = float(age[encounter_index])
            d['desired_miss_m'] = float(desired_miss)
            d['required_side_offset_m'] = route_excursion.tolist()
            if 'clearance_track_id' in tracking:
                d['clearance_track_id'] = tracking['clearance_track_id']
            d['external_gaps_m'] = self.last_external_gaps.tolist()
        avoiding = miss[1:-1] > miss[0]+.02
        if matched is not None:
            # A short positive translation is preferable to spinning when the
            # entire rolling arc and its brake tail have at least one cell of
            # measured/forecast clearance and advance toward the proposed side.
            rolling_out = ((end[3:5,:2]-state[:2]) @ normal)*signs[2:4]
            predicted_side = ((end[3:5,:2]-encounter) @ normal)*signs[2:4]
            avoiding[2:4] |= ((rolling_out > .5*h[11]) | (predicted_side > reach+h[11])) & (
                self.last_external_gaps[3:5] >= h[11])
            # Keep the established open-floor policy when the map gives all
            # feasible arcs the same outboard clearance. Apply the corridor
            # trade-off only where a measured flank comes within body reach
            # and the available arcs differ by at least one map cell.
            flank_limited = False
            if np.any(valid[1:-1]):
                out = self.outward_map_clearance(states[1:-1,:,:3],signs[:,None]*normal,snapshot)
                feasible_space = out[valid[1:-1]]
                flank_limited = bool(feasible_space.min() < radius and np.ptp(feasible_space) >= h[11])
                side_space = np.r_[np.inf,out,np.inf]
                d['outward_map_clearance_m'] = out.tolist()
            d['outward_map_limited'] = flank_limited
            if flank_limited:
                # A valid turn towards its proposed side may also be useful when
                # straight already has a large projected miss at the endpoint.
                # Require a translating sweep with two cells of external reserve.
                outward = ((end[1:7,:2]-state[:2]) @ normal)*signs[:6]
                avoiding[:6] |= ((outward > h[11]) & (advance[:6] >= h[11])
                                 & (self.last_external_gaps[1:7] >= 2.*h[11]))
        sides = 1+np.flatnonzero(valid[1:-1] & avoiding & progress)
        if pass_side:
            sides = sides[sides < 7]
        continuing = tracking.get('observed_detour_side')
        previous = self._obstruction_side
        if matched is not None and self._delivered_arc is not None:
            last_arc = self._delivered_arc
            if (last_arc['key'][:2] == (tracking['identity'], track)
                    and 0. <= now-last_arc['stamp'] <= h[15]):
                continuing = last_arc['key'][2]
        elif (matched is None and track is not None and previous is not None
                and previous[0] == tracking['identity'] and previous[3] == track
                and np.linalg.norm(previous[1]-hit) <= radius):
            continuing = previous[2]
        if matched is None and continuing is not None:
            same = sides[signs[sides-1] == continuing]
            # The last delivered side wins only while it still has a feasible
            # forward arc. A newly safe opposite arc can release a blocked side.
            if len(same):
                sides = same
        if pass_side and (continuing is None or continuing == pass_side or not len(sides)):
            # Once abreast, maximise progress along the route at the current
            # offset. Requiring ever more lateral miss would prevent passing.
            # Keep the parallel profile until it loses clearance; an unsafe
            # forward candidate can never displace a legal opposite-side arc.
            was_passing = (previous is not None and previous[0] == tracking['identity']
                           and previous[3] == track and previous[2] == pass_side and previous[4])
            minimum_gap = (1. if was_passing else 2.)*snapshot.header[11]
            passes = np.flatnonzero(valid[7:9] & (self.last_external_gaps[7:9] >= minimum_gap)
                                    & (advance[6:8] > .05)) + 7
            if len(passes):
                # The small outward bias is needed only if parallel travel
                # lacks room. Avoid switching it on/off for tiny score changes.
                forward = passes[0]
                if (was_passing or not len(sides)
                        or advance[forward-1] >= np.max(advance[sides-1])-.02):
                    if np.any(obstacle_velocity):
                        sides = np.r_[sides, forward]
                    else:
                        sides = np.array([forward])
        if (pass_side and continuing in (None,pass_side) and not len(sides) and valid[-1] and isinstance(snapshot,Snapshot)
                and snapshot.confirmed_single_stationary_track(track)):
            # In a tight passage a stop itself can have little long-horizon
            # margin. Keep the original slow arc first. If turning more sharply
            # sweeps the rear nearer the obstacle, try a gentler outward heading.
            old_external, old_details = self.last_external_gaps,self.last_evaluation_diagnostics
            old_stop_gaps = self.last_external_stop_gaps
            for tried,outward_angle in enumerate((.35,.25),start=1):
                extra = center[0].copy()
                target_yaw = np.arctan2(gear*axis[1],gear*axis[0])+outward_angle*pass_side
                z = state.copy()
                for k in range(self.H):
                    error = wrap(target_yaw-z[2])
                    cruise = min(self.limits['vmax'],abs(geometric[k+1,3]))
                    extra[k,0] = gear*.4*(cruise if limit is None else min(cruise,limit))*max(0.,np.cos(error))
                    extra[k,1] = np.clip(2.*error,-self.limits['wmax'],self.limits['wmax'])
                    z = self.advance(z,extra[k])
                _, allowed, minimum, predicted = self.evaluate(
                    state,extra[None],reference,arm_reference,snapshot,now,tracking)
                gap_extra = float(self.last_external_gaps[0])
                cell = snapshot.header[11]
                delta = predicted[0,-1,:2]-state[:2]
                forward, outward = delta@axis, pass_side*(delta@normal)
                stop_gap, end_gap = float(old_external[-1]), float(self.last_external_stop_gaps[0])
                improves = gap_extra >= stop_gap+.2*cell
                # In a parallel pass the body can approach a point by a few mm
                # before its rear clears. Compare the entire rollout AND its
                # fully-braked endpoint with standing still on the same map.
                passing_bottleneck = (not improves and max(left_gap,right_gap) >= 3.*cell
                                      and gap_extra >= stop_gap-.1*cell
                                      and end_gap >= old_stop_gaps[-1]+.03*cell
                                      and end_gap >= gap_extra+.05*cell
                                      and forward > 2.*cell and outward > .5*cell)
                if (allowed[0] and gap_extra >= .5*cell and (improves or passing_bottleneck)
                        and forward > .05 and outward > .2*cell):
                    # Same full-body rollout and brake tail, isolated static map.
                    static = replace(snapshot,groups=[],track_ids=())
                    self.evaluate(state,extra[None],reference,arm_reference,static,now,tracking)
                    static_gap = float(self.last_external_gaps[0])
                    if self.arm_position_servo:
                        lease = self.position_lease_brake_states(state,extra[0],lease=.30)
                    else:
                        lease = self.lease_brake_states(state,extra,lease=.30)
                    strict = replace(snapshot,hold_obstacle_endpoint_in_preview=False)
                    lease_gaps,_ = strict.query(self.spheres(lease),now+self.collision_dt*np.arange(len(lease)))
                    lease_gap = float(np.min(lease_gaps))
                    required_gap = (3. if passing_bottleneck else 2.)*cell
                    if min(static_gap,lease_gap) >= required_gap:
                        self.record_visual_rollouts(predicted,allowed)
                        self.previous = extra.copy()
                        self._obstruction_side = tracking['identity'],hit.copy(),pass_side,track,True
                        d.update(profile='cautious_alongside',cautious_gap_m=gap_extra,
                                 stop_gap_m=stop_gap,static_gap_m=static_gap,
                                 cautious_yaw_bias_rad=outward_angle,
                                 lease_gap_m=lease_gap,terminal_gap_m=end_gap,
                                 stop_terminal_gap_m=float(old_stop_gaps[-1]),
                                 pass_gap_comparison='passing_bottleneck' if passing_bottleneck else 'improving')
                        return (extra,predicted[0]),dict(mode='whole_body_fallback',intervention=True,
                            selection='obstruction_arc',selected_family='left' if pass_side>0 else 'right',
                            min_gap=float(minimum[0]),feasible=int(valid.sum())+1,candidates=len(u)+tried,
                            base_obstruction_search=d)
                self.record_checked_pass(predicted)
            rejoin = None
            if 'final_gear_goal' in tracking:
                rejoin = self.final_gear_rejoin(state,reference,arm_reference,snapshot,now,tracking,center,
                    body,matched,track,pass_side,old_external[-1],old_stop_gaps[-1])
            if rejoin is None:
                rejoin = self.parallel_pass(state,reference,arm_reference,snapshot,now,tracking,
                    u[7:9],u[-1],body,matched,axis,normal,pass_side,track)
            if rejoin is not None:
                control,path,minimum,evidence = rejoin
                self.previous = control.copy()
                self._obstruction_side = tracking['identity'],hit.copy(),pass_side,track,True
                d.update(evidence)
                return (control,path),dict(mode='whole_body_fallback',intervention=True,
                    selection='obstruction_arc',selected_family='left' if pass_side>0 else 'right',
                    min_gap=minimum,feasible=int(valid.sum())+1,candidates=len(u)+tried+2,
                    base_obstruction_search=d)
            self.last_external_gaps,self.last_evaluation_diagnostics = old_external,old_details
            self.last_external_stop_gaps = old_stop_gaps
        if not len(sides) and matched is not None and not pass_side and isinstance(snapshot, Snapshot):
            short = self.short_obstruction_arc(state, reference, arm_reference, snapshot, now,
                                               tracking, u, signs, axis, normal, continuing)
            if short is not None:
                result, details = short
                d.update(details, profile='short_arc')
                side = signs[d['first_step_template']-1]
                self.previous = result[0].copy()
                self._obstruction_side = tracking['identity'],hit.copy(),side,track,False
                return result,dict(mode='whole_body_fallback',intervention=True,selection='obstruction_arc',
                    selected_family='left' if side>0 else 'right',min_gap=d['short_min_gap'],
                    feasible=int(valid.sum())+sum(d['short_valid']),candidates=len(u)+len(d['short_valid']),
                    base_obstruction_search=d)
        # A pedestrian moving rapidly into the lane may stop there. Keep the
        # measured turning room before increasing speed. One velocity report
        # is insufficient: both observed edges must have advanced a full cell.
        closing = False
        if matched is not None and len(self._track_surfaces) >= 2:
            old_surface = self._track_surfaces[0][3].data[:,:2] @ normal
            current_surface = matched @ normal
            lateral_speed = obstacle_velocity @ normal
            lateral_center = .5*(current_surface.min()+current_surface.max()) - state[:2] @ normal
            into_lane = np.sign(lateral_speed)
            shifts = into_lane*np.array([current_surface.min()-old_surface.min(),
                                         current_surface.max()-old_surface.max()])
            remaining = max(0.,h[16]-max(0.,now-h[18]))
            uncertainty = h[25]+h[26]*remaining+.5*h[27]*remaining**2
            closing = (lateral_center*lateral_speed < 0. and np.min(shifts) >= h[11]
                       and abs(lateral_speed)*remaining >= reach
                       and abs(lateral_center) <= reach+uncertainty+.5*np.ptp(current_surface)+abs(lateral_speed)*remaining
                       and (hit-state[:2]) @ axis < 2.*reach + uncertainty)
        tight_stop = (not len(sides) and matched is not None and not pass_side and valid[-1]
                      and isinstance(snapshot,Snapshot) and snapshot.confirmed_single_stationary_track(track)
                      and self.last_external_gaps[-1] < 2.*h[11] and gear*state[3] < .01)
        if (closing or tight_stop) and valid[-1]:
            parked = float(self.last_external_stop_gaps[-1])
            original = self.last_external_gaps,self.last_external_stop_gaps,self.last_evaluation_diagnostics
            retreat = np.zeros_like(u[:1])
            speed = .5*self.limits['vmax']
            retreat[:,:,0] = -gear*(speed if limit is None else min(speed,limit))
            _,safe,minimum,path = self.evaluate(state,retreat,reference,arm_reference,snapshot,now,tracking)
            swept,terminal = float(self.last_external_gaps[0]),float(self.last_external_stop_gaps[0])
            self.last_external_gaps,self.last_external_stop_gaps,self.last_evaluation_diagnostics = original
            # While a resolved crossing is closing, a reverse target can
            # still issue forward speed under slew limits. Use the checked
            # parked candidate for that transition, then compare again.
            if (safe[0] and (not closing or gear*retreat[0,0,0] <= .01)
                    and (swept >= original[0][-1] or (closing and swept >= 2.*h[11]))
                    and terminal >= max(2.*h[11],parked+h[11])):
                d.update(retreat_from_tight_stop=bool(tight_stop),measured_crossing_approach=bool(closing),
                         stop_gap_m=parked,retreat_terminal_gap_m=terminal)
                self.previous = retreat[0].copy()
                return (retreat[0],path[0]),dict(mode='whole_body_fallback',intervention=True,
                    selection='obstruction_retreat',selected_family='retreat',min_gap=float(minimum[0]),
                    feasible=int(valid.sum())+1,candidates=len(u)+1,base_obstruction_search=d)
            if closing:
                # Parking was checked in the same batch. Wait while the
                # measured crossing consumes turning room and backing adds none.
                self.previous = None
                d['measured_crossing_approach'] = True
                return (u[-1],states[-1]),dict(mode='whole_body_fallback',intervention=True,
                    selection='obstruction_yield',selected_family='yield',min_gap=float(gap[-1]),
                    feasible=int(valid.sum()),candidates=len(u)+1,base_obstruction_search=d)
        if not len(sides):
            if (continuing is not None or not valid[0]) and valid[-1]:
                self.previous = None
                return (u[-1],states[-1]),dict(mode='whole_body_fallback',intervention=True,
                    selection='obstruction_yield',selected_family='yield',min_gap=float(gap[-1]),
                    feasible=int(valid.sum()),candidates=len(u),base_obstruction_search=d)
            if matched is not None and not valid[0] and not valid[-1]:
                # A crossing can make both forward arcs and parking unsafe later
                # in the preview. Try to yield space in the opposite gear before
                # spending the rest of the cycle on generic whole-body refinement.
                # A smooth sign reversal can still issue forward speed on the
                # first lease. Compare an explicit brake followed by retreat
                # in the same batch when the previous command still advances.
                previous_base = self.last_published_base
                issued_v = (previous_base[1][0] if previous_base is not None and
                            0. <= now-previous_base[0] <= 2.*self.dt else state[3])
                brake_first = gear*issued_v > .01
                retreat = np.repeat(center[:1],4 if brake_first else 3,axis=0)
                retreat[:,:,2:] = 0.
                speed = .5*self.limits['vmax']
                if limit is not None:
                    speed = min(speed, limit)
                retreat[:,:,0] = -gear*speed
                retreat[:,:,1] = 0.
                retreat[1:3,:,1] = np.array([.5*self.limits['wmax'], -.5*self.limits['wmax']])[:,None]
                if brake_first:
                    retreat[3,0] = 0.
                _, allowed, margin, paths = self.evaluate(
                    state,retreat,reference,arm_reference,snapshot,now,tracking)
                self.record_visual_rollouts(paths,allowed)
                d['retreat_valid'] = allowed.tolist()
                choices = np.flatnonzero(allowed)
                if len(choices):
                    # Prefer straight retreat unless steering gains a full cell.
                    gap_retreat = self.last_external_gaps
                    best = int(choices[np.argmax(gap_retreat[choices])])
                    if allowed[0] and gap_retreat[0] >= gap_retreat[best]-h[11]:
                        best = 0
                    if (brake_first and allowed[3] and gear*retreat[best,0,0] > .01
                            and gap_retreat[3] >= gap_retreat[best]-h[11]):
                        best = 3
                    d['retreat_first_step'] = ('brake' if best == 3 else
                        ('slowing_forward' if gear*retreat[best,0,0] > .01 else 'retreat'))
                    self.previous = retreat[best].copy()
                    return (retreat[best],paths[best]),dict(mode='whole_body_fallback',
                        intervention=True,selection='obstruction_retreat',selected_family='retreat',
                        min_gap=float(margin[best]),feasible=len(choices),candidates=len(u)+len(retreat),
                        base_obstruction_search=d)
                prefix = self.braked_progress_arc(state,reference,arm_reference,snapshot,now,
                    tracking,u,signs,axis,normal,pass_side,forward_violations)
                if prefix is not None:
                    result,details = prefix
                    d.update(details)
                    side = details['side_sign']
                    self._obstruction_side = tracking['identity'],hit.copy(),side,track,False
                    return result,dict(mode='whole_body_fallback',intervention=True,selection='obstruction_arc',
                        selected_family='left' if side>0 else 'right', min_gap=details['selected_min_gap_m'],
                        feasible=sum(details['braked_valid']),candidates=len(u)+len(retreat)+len(details['braked_valid'])+1,
                        base_obstruction_search=d)
                # Both entry points may still try validated arm/steering
                # alternatives. The generic candidates share the slew envelope.
                return None, d
            if continuing is not None:
                return None, dict(mode='whole_body_fallback', feasible=0, candidates=len(u),
                    base_obstruction_search=d, obstruction_side_blocked=True,
                    structured_valid=valid.tolist(), structured_external_gaps=self.last_external_gaps.tolist(),
                    **{'structured_'+k:v for k,v in self.last_evaluation_diagnostics.items()})
            return None, d
        # Once projected clearance is sufficient, prefer the less disruptive
        # feasible arc rather than maximizing distance from the reference.
        score = cost + 12.*np.maximum(0.,desired_miss-miss)
        if matched is not None:
            # Compare both sides on each scan; a one-cell switching cost
            # resists observation jitter but cannot reserve an unsafe corridor.
            cell = h[11]
            score -= 12.*np.minimum(self.last_external_gaps, radius)
            # Approximate how far the whole body would have to leave its route
            # to pass each edge at the encounter. The validated rollout remains
            # the authority for obstacles at all intermediate times.
            if flank_limited:
                score[sides] -= 12.*np.clip(side_space[sides],0.,radius)
                # Reserve space on both sides when that option exists. Do not trade
                # away a close forecast margin merely to move farther from the wall;
                # in a genuinely tight passage retain the original set of legal arcs.
                bottleneck = np.minimum(side_space,self.last_external_gaps)
                roomy = sides[bottleneck[sides] >= 2.*cell]
                if len(roomy):
                    sides = sides[bottleneck[sides] >= 1.75*cell]
                # Once both sides have checked arcs, the estimated excursion is a
                # tie-break, not an unlimited preference for the near edge of a person.
                excursion = np.where(signs[sides-1]>0.,route_excursion[0],route_excursion[1])
                score[sides] += 12.*np.minimum(excursion-excursion.min(),2.*cell)
            else:
                score[sides] += 12.*np.where(signs[sides-1]>0.,route_excursion[0],route_excursion[1])
            if continuing is not None:
                score[sides] += 12.*cell*(signs[sides-1] != continuing)
            moving = sides[(gear*u[sides,0,0] >= .01)
                & (self.last_external_gaps[sides] >= cell) & (advance[sides-1] >= cell)]
            if len(moving):
                # Keep low-clearance motion and checked rotations available
                # while giving verified, progressing arcs a useful head start.
                score[moving] -= 12.*cell
                ordinary = moving[moving < 5]
                if (not flank_limited and len(ordinary) and
                        (continuing is None or np.any(signs[ordinary-1] == continuing))):
                    # In open space reserve the outer turn for a blocked
                    # ordinary approach. Keep alongside passes eligible and
                    # never force a side change just to reduce steering.
                    # Keep a recently delivered wide template eligible on its
                    # side. The continuity check below can upshift it to normal.
                    prior = self._delivered_arc
                    held = (prior['template'] if prior and prior['key'] == (tracking['identity'],track,continuing)
                            and 0. <= now-prior['stamp'] <= h[15] else None)
                    retained = sides[(sides == held) & (sides >= 5) & (sides < 7)]
                    sides = np.r_[ordinary, retained, sides[sides >= 7]]
                    moving = moving[np.isin(moving, sides)]
        best = sides[np.argmin(score[sides])]
        if (matched is None and previous is not None and previous[0] == tracking['identity']
                and previous[3] == track and np.linalg.norm(previous[1]-hit) <= radius):
            same = sides[signs[sides-1] == previous[2]]
            if len(same):
                best = same[np.argmin(score[same])]
        track_id = tracking.get('clearance_track_id', tracking.get('local_track_id'))
        if matched is not None and continuing is not None:
            # A slight advantage should survive a second distinct observation.
            # Switch immediately if the current side closes or the opposing
            # side has a clear two-cell advantage at the encounter.
            same = sides[signs[sides-1] == continuing]
            stamp = float(h[18])
            pending = self._switch_evidence
            self._switch_evidence = None
            if len(same) and signs[best-1] != continuing:
                stay = int(same[np.argmin(score[same])])
                alternate = signs[best-1]
                needed_gain = route_excursion[int(continuing<0)]-route_excursion[int(alternate<0)]
                gap_gain = self.last_external_gaps[best]-self.last_external_gaps[stay]
                # Extra room on the flank cannot justify an immediate reversal
                # beyond the external reserve of the proposed opposite arc.
                outer_gain = (min(side_space[best]-side_space[stay],self.last_external_gaps[best]-cell)
                              if flank_limited else 0.)
                advantage = max(needed_gain,gap_gain,outer_gain)
                switch_key = (tracking['identity'],track,continuing)
                confirmed = (pending is not None and pending[0] == switch_key
                    and 0. < stamp-pending[1] <= h[15] and advantage >= cell)
                safe_same = same[self.last_external_gaps[same] >= cell]
                opposite = sides[signs[sides-1] == alternate]
                if (unsupported_motion and len(safe_same)
                        and self.last_external_gaps[opposite].max()-self.last_external_gaps[safe_same].max() < cell
                        and outer_gain < cell):
                    sides = safe_same  # Keep any later same-side template choice above this clearance too.
                    best = safe_same[np.argmin(score[safe_same])]
                    d['held_side_without_measured_shift'] = True
                elif (advantage < 2.*cell and not confirmed and
                        not (self.last_external_gaps[stay] < cell and gap_gain >= .5*cell)):
                    best = stay
                    if advantage >= cell:
                        self._switch_evidence = (switch_key,stamp)
        if matched is None and track_id is not None and continuing is None:
            # Compare equal-speed arcs that already passed full-body, braking,
            # voxel-miss, and forward-progress checks. A shared floor/self gap
            # is not a left/right signal; use the external map and forecasts.
            peers = sides[(sides-1)//2 == (best-1)//2]
            usable_gap = np.minimum(self.last_external_gaps, radius)
            wider = peers[np.argmax(usable_gap[peers])]
            if usable_gap[wider] - usable_gap[best] >= snapshot.header[11]:
                best = wider
            d.update(external_gaps_m=self.last_external_gaps.tolist(),
                     selected_clearance_m=float(self.last_external_gaps[best]))
            if 'clearance_track_id' in tracking:
                d['clearance_track_id'] = track_id
        if matched is not None and best < 7:
            side = signs[best-1]
            peers = sides[signs[sides-1] == side]
            # When possible pick a translating arc on the chosen side. The
            # progress and external-gap tests above apply to all such rows.
            best = self.keep_progressing_arc(best, peers, u, states, score, axis, normal,
                                             side, state, snapshot, track, tracking, now)
            if flank_limited and best in (5,6):
                # In a corridor also retain the ordinary arc's flank reserve.
                inner = peers[(peers < 5) & (gear*u[peers,0,0] >= .01)
                              & (advance[peers-1] >= cell)
                              & (self.last_external_gaps[peers] >= np.clip(self.last_external_gaps[best],2.*cell,3.*cell))
                              & (side_space[peers] >= np.clip(side_space[best],2.*cell,4.*cell))]
                if len(inner):
                    best = inner[np.argmin(score[inner])]
            if gear*u[best,0,0] < .01 and np.any(signs[moving-1] == side):
                movers = moving[signs[moving-1] == side]
                best = movers[np.argmin(score[movers])]
            deadline = tracking.get('refinement_deadline')
            if (self.last_external_gaps[best] >= 2.*cell
                    and (deadline is None or time.monotonic()+.016 < deadline)
                    and np.any(gear*(cruise_speeds[best-1]-u[best,:,0]) > .01)):
                # Only upgrade a chosen, roomy side arc. Re-integrate its exact
                # shaped commands and full stop; keep the original on failure.
                quicker = u[best:best+1].copy()
                quicker[0,:,0] = gear*np.maximum(gear*quicker[0,:,0], gear*cruise_speeds[best-1])
                side_cap = None if limit is None else max(limit,self.SIDE_CRUISE_MPS)
                original = self.last_external_gaps,self.last_external_stop_gaps,self.last_evaluation_diagnostics
                _,ok,reserve,path = self.evaluate(state,quicker,reference,arm_reference,snapshot,now,
                                                  dict(tracking,base_speed_limit=side_cap))
                swept = float(self.last_external_gaps[0])
                self.last_external_gaps,self.last_external_stop_gaps,self.last_evaluation_diagnostics = original
                if ok[0] and swept >= 2.*cell and (path[0,-1,:2]-states[best,-1,:2]) @ axis > .01:
                    u[best],states[best],gap[best] = quicker[0],path[0],reserve[0]
                    d['cruise_external_gap_m'] = swept
                    if limit is not None and np.any(np.abs(quicker[0,:,0]) > limit):
                        d['side_cruise_from_limit'] = float(limit)
            d.update(arc_template=int(best), side_sign=float(side), side_normal=(side*normal).tolist(),
                     cell_m=float(snapshot.header[11]), scan_timeout_s=float(snapshot.header[15]))
        side = signs[best-1]
        d['profile'] = 'alongside' if best >= 7 else ('wide' if best >= 5 else 'arc')
        self._obstruction_side = tracking['identity'], hit.copy(), side, track, best >= 7
        self.previous = u[best].copy()
        return (u[best],states[best]),dict(mode='whole_body_fallback',intervention=True,
            selection='obstruction_arc', selected_family=('left' if side>0 else 'right'),
            min_gap=float(gap[best]), feasible=int(valid.sum()), candidates=len(u),
            base_obstruction_search=d)

    def checked_rejoin(self,state,reference,arm_reference,snapshot,now,tracking,guidance):
        spatial = guidance is None
        if spatial:
            tracking = dict(tracking,rolling_detour=True)
            controls,_ = self.proposals(state,reference,arm_reference,tracking=tracking,reference_arm_only=True)
            controls[-1] = 0.
            # Unwind a preceding retreat with an explicit brake. Otherwise the
            # slew limiter can carry its negative speed into a forward lease.
            issued = self.last_published_base
            anchor_v = (issued[1][0] if issued is not None and 0. <= now-issued[0] <= 2.*self.dt
                        else state[3])
            if tracking['gear']*anchor_v < 0.:
                controls[:,0,:2] = 0.
        else:
            speed = guidance['speed']
            if tracking.get('base_speed_limit') is not None:
                speed = min(speed,tracking['base_speed_limit'])
            if speed <= .001:
                return None
            targets = [guidance['target']]*2
            if 'parallel_target' in guidance:
                targets.extend([guidance['parallel_target']]*2)
            points = np.asarray(targets+[guidance['target']])
            scales = np.asarray([1.,.5]*(len(targets)//2)+[0.])
            nominal,_ = self.proposals(state,reference,arm_reference,[(1.,0.)],
                                       tracking=tracking,reference_arm_only=True)
            controls = np.repeat(nominal[:1],len(points),axis=0)
            z = np.repeat(state[None],len(points),axis=0)
            gear = tracking['gear']
            for step in range(self.H):
                delta = points-z[:,:2]
                distance = np.linalg.norm(delta,axis=1)
                yaw = np.arctan2(gear*delta[:,1],gear*delta[:,0])
                at_target = distance < tracking['resume_distance']
                error = wrap(np.where(at_target,guidance['yaw'],yaw)-z[:,2])
                controls[:,step,0] = gear*np.minimum(speed,.9*distance)*np.maximum(0.,np.cos(error))*scales
                controls[at_target,step,0] = 0.
                controls[:,step,1] = np.clip(2.*error,-self.limits['wmax'],self.limits['wmax'])
                controls[-1,step] = 0.
                z = self.advance(z,controls[:,step])
        _,valid,gaps,states = self.evaluate(state,controls,reference,arm_reference,snapshot,now,tracking)
        self.record_visual_rollouts(states if spatial else states[:-1],valid if spatial else valid[:-1],reset=True)
        info = dict(mode='whole_body_fallback',intervention=True,feasible=int(valid.sum()),candidates=len(valid))
        if spatial:
            # Request the usual current-hit recheck at issue, including on a hold.
            search = dict(profile='forward_capture',targets=[p.tolist() for p in tracking['forward_capture_targets']],valid=valid.tolist())
            if 'local_track_id' in tracking:
                search['local_track_id'] = tracking['local_track_id']
            info['base_obstruction_search'] = search
        allowed = np.flatnonzero(valid if spatial else valid[:-1])
        if not len(allowed):
            if spatial:
                self.previous = None
                info.update(structured_external_gaps=self.last_external_gaps.tolist(),
                            **{'structured_'+k:v for k,v in self.last_evaluation_diagnostics.items()})
                return None,info
            return None
        chosen = int(allowed[0])
        if spatial:
            info['selection'] = 'forward_capture' if np.any(controls[chosen,:,:2]) else 'forward_capture_wait'
        else:
            if chosen >= 2:
                guidance = dict(guidance,target=guidance['parallel_target'],
                    remaining=float(np.linalg.norm(points[chosen]-state[:2])),parallel_fallback=True)
            info.update(selection='detour_rejoin',selected_family=guidance['side'],pass_guidance=guidance)
        self.previous = controls[chosen].copy()
        return (controls[chosen],states[chosen]),dict(info,min_gap=float(gaps[chosen]))

    @reuse_plan_geometry
    def plan(self,state,reference,arm_reference,snapshot,now,tracking=None):
        obstruction = {}
        if tracking is not None:
            live_detour = ('approach_speed_limit' in tracking or 'pass_guidance' in tracking or 'local_route_track' in tracking
                           or ('base_obstruction' in tracking and 'detour_geometry' in tracking))
            if live_detour:
                tracking = self.start_detour_ramp(tracking,now)
            elif now <= self._detour_ramp_until:
                tracking = dict(tracking, rolling_detour=True)
        guidance = None if tracking is None else tracking.get('pass_guidance')
        if (guidance is not None and ('local_route_track' in tracking or 'base_obstruction' in tracking)
                and any(ident == guidance['track_id'] and np.any(velocity)
                        for ident,(velocity,_) in zip(getattr(snapshot,'track_ids',()),
                                                      getattr(snapshot,'groups',())))):
            # A moving person can close a previously clear route back to the
            # reference. Re-open both sides against this scan before rejoining.
            guidance = None
        targets = None if tracking is None else tracking.get('forward_capture_targets')
        if guidance is not None and targets is not None:
            axis = tracking['gear']*np.array([np.cos(state[2]),np.sin(state[2])])
            if (np.asarray(guidance['target'])-state[:2]) @ axis <= 0.:
                guidance = None
        if guidance is not None:
            solved = self.checked_rejoin(state,reference,arm_reference,snapshot,now,tracking,guidance)
            if solved is not None:
                return solved
        local_tracking = None
        early_search = tracking if tracking is not None and tracking.get('base_obstruction') is not None else None
        if early_search is None and tracking is not None and 'local_route_track' in tracking:
            track_id,hit = tracking['local_route_track']
            local_tracking = dict(tracking,base_obstruction=hit,local_track_id=track_id)
            samples = tracking['base_samples']
            paused = np.linalg.norm(samples[-1,:2]-samples[0,:2]) < tracking['resume_distance']
            moving = any(ident == track_id and np.any(velocity) for ident,(velocity,_) in
                         zip(getattr(snapshot,'track_ids',()),getattr(snapshot,'groups',())))
            # These tracks trigger the same local search regardless of nominal clearance.
            if paused or moving:
                early_search = local_tracking
        if early_search is not None:
            result,obstruction = self.obstruction_arcs(state,reference,arm_reference,snapshot,now,early_search)
            if result is not None or obstruction.get('obstruction_side_blocked'):
                return result,obstruction
        elif local_tracking is None:
            self._obstruction_side = None
        if targets is not None:
            # A rearward timed seed (including its random or reverse variants)
            # is never an alternative to a blocked forward spatial capture.
            return self.checked_rejoin(state,reference,arm_reference,snapshot,now,
                                       local_tracking or tracking, guidance=None)
        # First test continuing nominal base progress while changing only the
        # arm. Broader base maneuvers are generated if this set is infeasible.
        search_deadline = tracking.get('refinement_deadline') if tracking is not None else None
        batch_start = time.monotonic() if search_deadline is not None else 0.
        # After a checked crossing blocks arcs, parking and retreat, the broader
        # batch already contains every nominal arm posture as its first base mode.
        combined = bool(early_search is not None and 'retreat_valid' in obstruction)
        us,labels=self.proposals(state,reference,arm_reference,None if combined else [(1.,0.)],tracking=tracking)
        cost,valid,gaps,states = self.evaluate(state,us,reference,arm_reference,snapshot,now,tracking=tracking)
        self.record_visual_rollouts(states, valid, reset=True)
        external_gaps=self.last_external_gaps.copy()
        intervention=not valid[0] or external_gaps[0]<.12
        if local_tracking is not None and early_search is None and external_gaps[0] < .12:
            nominal_evidence = self.last_evaluation_diagnostics
            result,obstruction = self.obstruction_arcs(state,reference,arm_reference,snapshot,now,local_tracking)
            if result is not None or obstruction.get('obstruction_side_blocked'):
                return result,obstruction
            obstruction = obstruction.get('base_obstruction_search', obstruction)
            self.last_external_gaps = external_gaps
            self.last_evaluation_diagnostics = nominal_evidence
            if not self.collect_search_batches:
                self.record_visual_rollouts(states,valid,reset=True)
        if not intervention:
            self.previous=us[0].copy()
            return (us[0],states[0]),{'feasible':int(valid.sum()),'candidates':len(us),
                'cost':float(cost[0]),'min_gap':float(gaps[0]),'external_min_gap':float(external_gaps[0]),
                'arm_motion':float(np.linalg.norm(states[0,-1,5:11]-state[5:11])),
                'intervention':False,'mode':'nominal', **({'base_obstruction_search':obstruction} if obstruction else {})}
        nominal = None
        if combined:
            nominal = np.array([label[0] >= 0 and (i == 0 or label[0] != labels[i-1][0])
                                for i,label in enumerate(labels)])
        arm_only = bool(np.any(valid[nominal]) if combined else np.any(valid))
        mode = 'arm_only' if arm_only else 'whole_body_fallback'
        if not arm_only and not combined:
            # A forecast can invalidate nominal tracking before any single track
            # is nominated. Its generic escape must share the same command bounds.
            if tracking is not None and getattr(snapshot, 'groups', ()):
                tracking = self.start_detour_ramp(tracking,now)
            if search_deadline is not None:
                batch_start = time.monotonic()
            us,labels=self.proposals(state,reference,arm_reference,tracking=tracking)
            cost,valid,gaps,states=self.evaluate(state,us,reference,arm_reference,snapshot,now,tracking=tracking)
            self.record_visual_rollouts(states, valid, reset=True)
        diagnostics={
            **({'base_obstruction_search':obstruction} if obstruction else {}),
            'structured_labels':[list(x) for x in labels],
            'structured_valid':valid.tolist(), 'structured_costs':cost.tolist(),
            'structured_external_gaps':self.last_external_gaps.tolist(),
            **{'structured_'+k:v for k,v in self.last_evaluation_diagnostics.items()},
        }
        ids = np.flatnonzero(valid & nominal if combined and arm_only else valid)
        # A finite posture library is not an infeasibility proof. Even if all
        # seeds fail, refine the least violating one within the same bounded
        # sampling budget. Every result still needs full collision acceptance.
        best = ids[np.argmin(cost[ids])] if len(ids) else int(np.argmax(gaps))
        seed = us[best]
        # Compare the remaining wall time against an actual complete evaluation
        # on this scan. Do not spend the command revalidation reserve trying to
        # improve a candidate which already passed the rollout and brake checks.
        limited = False
        if search_deadline is not None:
            checked_at = time.monotonic()
            batch_cost = checked_at - batch_start
            # An empty batch still has to reserve time for the latest-map hold.
            # Estimate the draw from this cycle's measured structured workload.
            random_cost = (batch_cost*math.sqrt(min(1., (self.random_samples+1.)/(len(us)+1.)))
                           if obstruction.get('retreat_valid') is not None else 0.)
            if not len(ids) and checked_at+random_cost >= search_deadline:
                return None, dict(diagnostics, feasible=0, candidates=len(us), mode=mode,
                                  search_budget_stop='before_random')
            limited = bool(len(ids) and checked_at + batch_cost >= search_deadline)
        sample_count = 0 if limited else self.random_samples
        ec=eg=np.empty(0);ev=np.empty(0,dtype=bool);es=np.empty((0,self.H+1,17))
        if sample_count:
            noise = np.zeros((sample_count,self.H,8))
            sigma = np.r_[.012,.08,np.full(6,.035)]
            if arm_only: sigma[:2] = 0.
            for k in range(self.H):
                noise[:,k] = (.75*noise[:,k-1] if k else 0.)+self.rng.normal(size=(sample_count,8))*sigma
            if not self.enabled:noise[:,:,2:] = 0.
            extras = seed[None,:,:]+noise
            ec,ev,eg,es = self.evaluate(state,extras,reference,arm_reference,snapshot,now,tracking=tracking)
            self.record_visual_rollouts(es, ev)
            if search_deadline is not None:
                after_random = time.monotonic()
                limited = after_random + (after_random - checked_at) >= search_deadline
        diagnostics.update(random_valid=ev.tolist(), random_gaps=eg.tolist())
        attempted = len(us) + sample_count
        if not len(ids) and not np.any(ev):
            return None,dict(diagnostics,feasible=0,candidates=attempted,
                             min_gap=float(max(np.max(gaps),np.max(eg) if len(eg) else -np.inf)),mode=mode)

        random_ids = np.flatnonzero(ev)
        if len(random_ids) and (not len(ids) or ec[random_ids].min() < cost[best]):
            e = random_ids[np.argmin(ec[random_ids])]
            selected,score,gap,prediction = extras[e],ec[e],eg[e],es[e]
        else:
            selected,score,gap,prediction = us[best],cost[best],gaps[best],states[best]
        if limited:
            diagnostics['search_budget_stop'] = 'after_random' if sample_count else 'after_structured'
        else:
            same = [i for i in ids if labels[i] == labels[best]]
            pool = us[same]
            if len(random_ids):
                pool = np.concatenate([pool,extras[ev]])
            pc = np.r_[cost[same],ec[ev]]
            w = np.exp(-(pc-pc.min())/.15);w/=w.sum()
            mean = np.sum(pool*w[:,None,None],axis=0)
            if arm_only: mean[:,:2] = seed[:,:2]
            mc,mv,mg,ms = self.evaluate(state,mean[None],reference,arm_reference,snapshot,now,tracking=tracking)
            self.record_visual_rollouts(ms, mv)
            attempted += 1
            if mv[0] and mc[0] <= score+.03:
                selected,score,gap,prediction = mean,mc[0],mg[0],ms[0]
        self.previous = selected.copy()
        return (selected,prediction),dict(diagnostics,**{'feasible':int(valid.sum()+ev.sum()),'candidates':attempted,
            'cost':float(score),'min_gap':float(gap),'arm_motion':float(np.linalg.norm(prediction[-1,5:11]-state[5:11])),
            'intervention':True,'mode':mode})

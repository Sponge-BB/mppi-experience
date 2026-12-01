"""Whole-body sampling controller using REMANI geometry and observations.

The arm geometry is recomputed for every predicted configuration.  The native
ESDF and observed dynamic points are inputs; scenario truth is never imported.
Units are metres, seconds and radians.  This is a kinematic/lagged-velocity
model, not a torque controller or a continuous-time safety certificate.
"""
from dataclasses import dataclass
from functools import wraps
import ctypes
import math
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
        return cls(h, field, groups, track_ids=tuple(track_ids))

    def fresh(self, now):
        h = self.header
        return bool(h[4] == 1 and (h[28] == 0 or h[19] == 1) and
                    -.05 <= now - h[3] <= h[15] and
                    (h[28] == 0 or -.05 <= now - h[18] <= h[15]))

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
            # A longer vehicle preview keeps the last predicted obstacle surface
            # and grows its margin. A live command uses the original, strict map.
            motion_time = np.minimum(future, h[16]) if self.hold_obstacle_endpoint_in_preview else future
            uncertainty = h[25]+h[26]*future+.5*h[27]*future**2
            for velocity,tree in self.groups:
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
        self._tracking_key = None
        self._tracking_capture = False
        self._tracking_gear = None
        # Populated only for a subscribed, rate-limited visualization cycle.
        # Reuse evaluated states; never rerun a rollout or a collision query.
        self.capture_rollouts = False
        self.visual_rollouts = None

    def record_visual_rollouts(self, states, valid, reset=False):
        if not self.capture_rollouts:
            return
        candidates = states[:32, :64, :3].copy()
        flags = np.asarray(valid[:32], dtype=bool).copy()
        if not reset and self.visual_rollouts is not None:
            old, old_flags = self.visual_rollouts
            candidates = np.concatenate((old, candidates))[:32]
            flags = np.concatenate((old_flags, flags))[:32]
        self.visual_rollouts = candidates, flags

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
            if tracking is not None:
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
        if self.previous is not None and len(base_modes)>1:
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

    def evaluate(self, state, controls, reference, arm_reference, snapshot, now, tracking=None):
        controls = np.asarray(controls, dtype=float)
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

    def obstruction_arcs(self, state, reference, arm_reference, snapshot, now, tracking):
        """Compare straight/left/right on the same fresh base obstruction and arm reference."""
        samples = tracking['base_samples']
        gear = tracking['gear']
        hit = np.asarray(tracking['base_obstruction'], dtype=float)
        motion = samples[-1,:2]-samples[0,:2]
        travel = np.linalg.norm(motion)
        limit = tracking.get('base_speed_limit')
        if travel < tracking['resume_distance'] or (limit is not None and limit <= .001):
            return None, {}  # Frozen progress, terminal alignment or a gear boundary.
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
        center, _ = self.proposals(state, reference, arm_reference, [(1.,0.)],
                                   tracking=tracking, reference_arm_only=True)
        # Compare the two sides at normal and yielding speed in one batch.
        # A checked stop is also available if a near crossing closes both sides.
        u = np.repeat(center[:1], 6, axis=0)
        u[-1] = 0.
        if limit is not None:
            u[:,:,0] = np.clip(u[:,:,0], -limit, limit)
        z = np.repeat(state[None], 4, axis=0)
        for k in range(self.H):
            delta = waypoints-z[:,:2]
            past = delta@axis <= 0.
            direction = np.where(past[:,None], axis, delta)
            error = wrap(np.arctan2(gear*direction[:,1], gear*direction[:,0])-z[:,2])
            u[1:5,k,0] *= np.array([.9,.9,.5,.5])*np.maximum(0., np.cos(error))
            u[1:5,k,1] = np.clip(2.*error,-self.limits['wmax'],self.limits['wmax'])
            z = self.advance(z,u[1:5,k])
        cost, valid, gap, states = self.evaluate(state,u,reference,arm_reference,snapshot,now,tracking=tracking)
        self.record_visual_rollouts(states,valid,reset=True)
        # Rank clearance of the *known point* beyond the finite rollout using a
        # tangent, never as a collision certificate. Acceptance above includes
        # every sphere on the actual rollout and its braking tail.
        end = states[:,-1]
        headings = gear*np.stack((np.cos(end[:,2]),np.sin(end[:,2])),axis=1)
        delta = hit-end[:,:2]
        extrap = np.maximum(0.,np.sum(delta*headings,axis=1))
        miss = np.minimum(np.linalg.norm(delta-extrap[:,None]*headings,axis=1),
                          np.min(np.linalg.norm(states[:,:,:2]-hit,axis=2),axis=1))
        d = dict(hit_xy=hit.tolist(), valid=valid.tolist(), projected_miss_m=miss.tolist())
        sides = np.flatnonzero(valid & np.isin(np.arange(6), [1,2,3,4]) & (miss > miss[0]+.02)
                               & (((end[:,:2]-state[:2])@axis) > .02))
        continuing = tracking.get('observed_detour_side')
        if continuing is not None:
            same = sides[signs[sides-1] == continuing]
            # The last delivered side wins only while it still has a feasible
            # forward arc. A newly safe opposite arc can release a blocked side.
            if len(same):
                sides = same
        if not len(sides):
            if (continuing is not None or not valid[0]) and valid[-1]:
                self.previous = None
                return (u[-1],states[-1]),dict(mode='whole_body_fallback',intervention=True,
                    selection='obstruction_yield',selected_family='yield',min_gap=float(gap[-1]),
                    feasible=int(valid.sum()),candidates=len(u),base_obstruction_search=d)
            if continuing is not None:
                return None, dict(mode='whole_body_fallback', feasible=0, candidates=len(u),
                    base_obstruction_search=d, obstruction_side_blocked=True,
                    structured_valid=valid.tolist(), structured_external_gaps=self.last_external_gaps.tolist(),
                    **{'structured_'+k:v for k,v in self.last_evaluation_diagnostics.items()})
            return None, d
        # Once projected clearance is sufficient, prefer the less disruptive
        # feasible arc rather than maximizing distance from the reference.
        score = cost + 12.*np.maximum(0.,width-miss)
        best = sides[np.argmin(score[sides])]
        previous = self._obstruction_side
        if previous is not None and previous[0] == tracking['identity'] and np.linalg.norm(previous[1]-hit) <= radius:
            same = sides[signs[sides-1] == previous[2]]
            if len(same):
                best = same[np.argmin(score[same])]
        track_id = tracking.get('clearance_track_id')
        if track_id is not None and continuing is None:
            # Compare equal-speed arcs that already passed full-body, braking,
            # voxel-miss, and forward-progress checks. A shared floor/self gap
            # is not a left/right signal; use the external map and forecasts.
            peers = sides[(sides-1)//2 == (best-1)//2]
            usable_gap = np.minimum(self.last_external_gaps, radius)
            wider = peers[np.argmax(usable_gap[peers])]
            if usable_gap[wider] - usable_gap[best] >= snapshot.header[11]:
                best = wider
            d.update(clearance_track_id=track_id, external_gaps_m=self.last_external_gaps.tolist(),
                     selected_clearance_m=float(self.last_external_gaps[best]))
        side = signs[best-1]
        self._obstruction_side = tracking['identity'], hit.copy(), side
        self.previous = u[best].copy()
        return (u[best],states[best]),dict(mode='whole_body_fallback',intervention=True,
            selection='obstruction_arc', selected_family=('left' if side>0 else 'right'),
            min_gap=float(gap[best]), feasible=int(valid.sum()), candidates=len(u),
            base_obstruction_search=d)

    def measured_crossing(self, state, snapshot, now, tracking):
        """Return a measured body crossing the current travel corridor, if any."""
        if (tracking is None or not snapshot.groups or not snapshot.fresh(now)
                or snapshot.header[28] != 1 or len(snapshot.track_ids) != len(snapshot.groups)):
            return None
        samples = tracking['base_samples']
        axis = samples[-1,:2] - samples[0,:2]
        length = np.linalg.norm(axis)
        if length > tracking['resume_distance']:
            axis = axis/length
        else:
            if samples[0,5] <= tracking['yaw_hold_speed']:
                return None
            axis = tracking['gear']*np.array([np.cos(samples[0,2]), np.sin(samples[0,2])])
        normal = np.array([-axis[1], axis[0]])
        h = snapshot.header
        fixed = self.model.fixed_spheres
        body_width = np.max(np.abs(fixed[:,1])+fixed[:,3]) + h[11]
        body_length = np.max(np.abs(fixed[:,0])+fixed[:,3]) + h[11]
        top = np.max(fixed[:,2]+fixed[:,3]) + h[11]
        remaining = h[16]-max(0., now-h[18])
        if remaining <= 0.:
            return None
        candidate = None
        for track_id, (velocity, tree) in zip(snapshot.track_ids, snapshot.groups):
            if track_id <= 0 or int(track_id) != track_id:
                continue
            lateral_v = velocity[:2] @ normal
            if abs(lateral_v) <= max(h[11]/remaining, abs(velocity[:2] @ axis)):
                continue
            points = tree.data[tree.data[:,2] <= top, :2]
            if not len(points):
                continue
            points = points + max(0., now-h[18])*velocity[:2] - state[:2]
            forward = points @ axis
            margin = h[25] + h[26]*h[16] + .5*h[27]*h[16]**2
            if np.max(forward) <= 0. or np.min(forward) > self.H*self.dt*self.limits['vmax']+body_length+margin:
                continue
            lateral = points @ normal
            near, far = min(lateral), max(lateral)
            future_margin = body_width + margin
            crossing = (lateral_v > 0. and near <= body_width and far+lateral_v*remaining >= -future_margin
                        or lateral_v < 0. and far >= -body_width and near+lateral_v*remaining <= future_margin)
            if crossing:
                direction = -np.sign(lateral_v)
                if candidate is not None and (candidate[0] != track_id or candidate[2] != direction):
                    return None
                candidate = int(track_id), axis, direction
        return candidate

    def crossing_yield(self, state, reference, arm_reference, snapshot, now, tracking, nominal, crossing):
        """Compare straight tracking, waiting and a bounded arc behind the measured crossing."""
        track_id, axis, turn = crossing
        normal = np.array([-axis[1], axis[0]])
        body = self.model.fixed_spheres
        width = np.max(np.abs(body[:,1])+body[:,3])
        gear = tracking['gear']
        cap = self.limits['vmax']
        if tracking.get('base_speed_limit') is not None:
            cap = min(cap,tracking['base_speed_limit'])
        if cap <= .001:
            return None
        durations = [0., .30, .60, .90]
        count = len(durations)
        curved_seconds = np.array([.9,1.5,2.1,.9,1.5,2.1])
        curved_start = count*2
        reserve_start = curved_start+len(curved_seconds)
        u = np.repeat(nominal[None], reserve_start+len(curved_seconds)+1, axis=0)
        for i,duration in enumerate(durations):
            steps = min(self.H, round(duration/self.dt))
            u[i,:steps,0] *= .5
            u[i,steps:] = 0.
            u[count+i] = u[i]
            # The last observed crossing can make a fixed stop unsafe at the
            # far end of the preview. Test braking now with a bounded retreat
            # still available later, as well as the same prefix without retreat.
            begin = min(self.H, steps + max(1, round(.30/self.dt)))
            end = max(begin, self.H-max(1, round(.45/self.dt)))
            retreat_speed = .55*self.limits['vmax']
            limit = tracking.get('base_speed_limit')
            if limit is not None:
                retreat_speed = min(retreat_speed, limit)
            u[count+i,begin:end,0] = -tracking['gear']*retreat_speed
        curved = u[curved_start:reserve_start]
        z = np.repeat(state[None],len(curved),axis=0)
        tangent_yaw = np.arctan2(gear*axis[1], gear*axis[0])
        ref_speed = min(cap,tracking['base_samples'][0,5])
        if abs(tracking['base_samples'][0,3]) < .001:
            ref_speed = min(ref_speed, .10)
        scales = np.array([.5,.5,.5,.8,.8,.8])
        for k in range(self.H):
            lateral = (z[:,:2]-tracking['base_samples'][0,:2]) @ normal
            to_cleared_side = np.clip(.65*(1.-turn*lateral/max(.05,width)),0.,.65)
            error = wrap(tangent_yaw + turn*to_cleared_side-z[:,2])
            curved[:,k,0] = gear*ref_speed*scales*np.maximum(0.,np.cos(error))
            curved[:,k,1] = np.clip(2.*error,-self.limits['wmax'],self.limits['wmax'])
            curved[k*self.dt >= curved_seconds,k] = 0.
            z = self.advance(z,curved[:,k])
        for i, duration in enumerate(curved_seconds):
            u[reserve_start+i] = curved[i]
            begin = min(self.H,int(round((duration+.30)/self.dt)))
            end = max(begin,self.H-max(1,round(.45/self.dt)))
            u[reserve_start+i,begin:end,0] = -gear*min(.55*self.limits['vmax'],cap)
        cost, valid, gaps, states = self.evaluate(state,u,reference,arm_reference,snapshot,now,tracking)
        self.record_visual_rollouts(states,valid,reset=True)
        if valid[-1] and self.last_external_gaps[-1]>=.12 and tracking.get('base_obstruction') is None:
            return None
        delta = states[:,-1,:2]-state[:2]
        candidate_ids = np.arange(len(valid))
        arcs = np.flatnonzero(valid & (candidate_ids>=curved_start) & (candidate_ids<reserve_start)
                              & (delta@axis > .035) & (turn*(delta@normal)>.008)
                              & (self.last_external_gaps>=.03))
        reserve_arcs = []
        for i,duration in enumerate(curved_seconds):
            idx = reserve_start+i
            step = min(self.H, int(round(duration/self.dt)))
            prefix = states[idx,step,:2]-state[:2]
            yaw_change = turn*wrap(states[idx,step,2]-state[2])
            if valid[idx] and self.last_external_gaps[idx]>=.06 and prefix@axis>.035 and yaw_change>.10:
                reserve_arcs.append(idx)
        choices = np.flatnonzero(valid[:curved_start])
        if len(arcs):
            best = arcs[np.argmin(cost[arcs])]
        elif reserve_arcs:
            best = reserve_arcs[np.argmin(cost[reserve_arcs])]
        elif np.any(choices<count):
            direct = choices[choices<count]
            best = direct[np.argmin(cost[direct])]
        elif not len(choices):
            return None
        else:
            # When every stationary-ended forward prefix requires a future
            # retreat, brake as early as geometry allows. Re-evaluate on the
            # next scan before asking for a reverse command.
            best = choices[0]
        self.previous = u[best].copy()
        search = dict(crossing_track_id=track_id, valid=valid.tolist(),
                      external_gaps_m=self.last_external_gaps.tolist(),
                      forward_interval_s=(curved_seconds[(best-curved_start)%len(curved_seconds)] if best>=curved_start else durations[best % count]),
                      retreat_in_preview=bool(count<=best<curved_start or best>=reserve_start), measured_back_side=int(turn))
        if tracking.get('base_obstruction') is not None:
            search['hit_xy'] = list(tracking['base_obstruction'])
        return (u[best],states[best]),dict(mode='whole_body_fallback', intervention=True,
            selection=('crossing_arc' if best>=curved_start else 'crossing_yield'),
            selected_family=(('left' if turn>0 else 'right') if best>=curved_start else 'yield'), feasible=int(valid.sum()),
            candidates=len(u), min_gap=float(gaps[best]), base_obstruction_search=search)

    def overhead_on_route(self, state, posture, snapshot, tracking):
        """Classify interference with the measured arm separately from the fixed base using the ESDF."""
        samples = tracking['base_samples']
        axis = np.array([np.cos(state[2]),np.sin(state[2])])*tracking['gear']
        progress = (samples[-1,:2]-state[:2])@axis
        # A short extension beyond the finite preview gives a slow joint time to retract.
        # The forward classifier is used only on a near-straight forward segment.
        if progress < .06 or abs(wrap(samples[-1,2]-state[2])) > .45:
            return None
        poses = np.tile(state[:3],(16,1))
        travel = np.linspace(0.,1.20,len(poses))
        poses[:,:2] += travel[:,None]*axis
        spheres = self.model.body_spheres(np.tile(posture,(len(poses),1)), poses)
        fixed = len(self.model.fixed_spheres)
        h=snapshot.header
        f=(spheres[:,:,:3]-h[8:11])/h[11]-.5
        in_field=np.all((f>=0)&(f<np.array(snapshot.distance.shape)-1),axis=-1)
        distances=map_coordinates(snapshot.distance,np.moveaxis(f,-1,0),order=1,prefilter=False,mode='nearest')
        distances=np.where(in_field,distances-spheres[:,:,3],np.inf)
        fixed_gap=np.min(distances[:,:fixed],axis=1)-h[11]
        fixed_top=np.max(spheres[0,:fixed,2]+spheres[0,:fixed,3])
        arm_dist=np.where(spheres[:,fixed:,2]-spheres[:,fixed:,3]>fixed_top+.025,distances[:,fixed:],np.inf)
        arm_gap=np.min(arm_dist,axis=1)
        eligible=(arm_gap<.115)&(fixed_gap>.09)&(fixed_gap>arm_gap+.08)&np.all(in_field[:,:fixed],axis=1)
        if not np.any(eligible):
            return None
        k=int(np.flatnonzero(eligible)[0])
        j=int(np.argmin(arm_dist[k]))
        return spheres[k,fixed+j,:3].copy(),axis

    def compact_arm_posture(self,state):
        # Select a reachable low posture from the current measured joints.
        # Every commanded path to it is subsequently checked, including braking.
        q=state[5:11]
        shifts=np.stack(np.meshgrid([-1.,0.,1.],[-1.,0.,1.],[-1.,0.,1.]),axis=-1).reshape((-1,3))
        qs=np.tile(q,(len(shifts),1))
        joint_ids=[1,2,4]
        qs[:,joint_ids]+=shifts*self.vmax[joint_ids]*3.8
        qs=np.clip(qs,self.qmin,self.qmax)
        spheres=self.model.arm_spheres(qs)
        peak=np.max(spheres[:,:,2]+spheres[:,:,3],axis=1)
        reach=np.max(np.linalg.norm(spheres[:,:,:2],axis=-1)+spheres[:,:,3],axis=1)
        valid=self.model.configuration_gaps_batch(qs,spheres)>=0.
        score=peak+.08*reach+.004*np.sum((qs-q)**2,axis=1)
        return qs[int(np.argmin(np.where(valid,score,np.inf)))].copy()

    def overhead_retraction(self,state,reference,arm_reference,snapshot,now,tracking):
        if not self.enabled or tracking is None or not hasattr(self.model,'fixed_spheres'):
            return None
        episode=getattr(self,'_overhead_episode',None)
        posture=state[5:11] if episode is None else episode['original_q']
        hazard=self.overhead_on_route(state,posture,snapshot,tracking)
        if episode is None:
            if hazard is None:
                return None
            point,axis=hazard
            returns=getattr(self,'arm_returns',None)
            if returns is None:
                return None
            proof=returns.evidence(now,point,self.model.body_spheres(state[5:11],state[:3]),len(self.model.fixed_spheres))
            if proof is None:
                return None
            xy=point[:2]
            episode={'entry_support':proof,'original_q':posture.copy(),'target':self.compact_arm_posture(state),
                     'last_seen':now,'witness':xy,'direction':axis}
            self._overhead_episode=episode
        elif hazard is not None:
            episode['last_seen']=now
        relative=state[:2]-episode['witness']
        passed=relative@episode['direction']>.60 or np.linalg.norm(relative)>2.
        if passed or now-episode['last_seen']>8.:
            self._overhead_episode=None
            return None
        target=episode['target']
        measured=self.model.arm_spheres(state[5:11]); folded=self.model.arm_spheres(target)
        lowering=np.max(measured[:,2]+measured[:,3]) > np.max(folded[:,2]+folded[:,3])+.025
        # A hold and a low-speed advance are both fully rolled out. Prioritize
        # yielding base motion until the slower arm physically lowers itself.
        modes=[(0.,0.)] if lowering else [(0.,0.),(.35,0.)]
        u,labels=self.proposals(state,reference,target,base_modes=modes,tracking=tracking,reference_arm_only=True)
        # proposals() may append the previous full-speed solution on calls with
        # multiple base modes. That solution is outside the retraction policy.
        u=u[:len(modes)]
        cost,valid,gaps,pred=self.evaluate(state,u,reference,arm_reference,snapshot,now,tracking=tracking)
        ids=np.flatnonzero(valid)
        info=dict(mode='whole_body_fallback',selection='overhead_arm_retraction',
                  upper_return_support=episode['entry_support'],
                  selected_family='arm_lower_hold' if lowering else 'arm_lower_creep',
                  candidates=len(u),feasible=int(valid.sum()),intervention=True,structured_valid=valid.tolist(),
                  structured_external_gaps=self.last_external_gaps.tolist(),
                  **{'structured_'+k:v for k,v in self.last_evaluation_diagnostics.items()})
        self.record_visual_rollouts(pred,valid,reset=True)
        if not len(ids):
            return None,info
        best=int(ids[np.argmin(cost[ids])])
        self.previous=u[best].copy()
        info.update(min_gap=float(gaps[best]),external_min_gap=float(self.last_external_gaps[best]),
                    arm_motion=float(np.linalg.norm(pred[best,-1,5:11]-state[5:11])))
        return (u[best],pred[best]),info

    @reuse_plan_geometry
    def plan(self,state,reference,arm_reference,snapshot,now,tracking=None):
        obstruction = {}
        crossing = self.measured_crossing(state,snapshot,now,tracking)
        if crossing is not None:
            nominal,_ = self.proposals(state,reference,arm_reference,[(1.,0.)],tracking,reference_arm_only=True)
            selected = self.crossing_yield(state,reference,arm_reference,snapshot,now,tracking,nominal[0],crossing)
            if selected is not None:
                return selected
        protection=self.overhead_retraction(state,reference,arm_reference,snapshot,now,tracking)
        if protection is not None:
            return protection
        if tracking is not None and tracking.get('base_obstruction') is not None:
            result, obstruction = self.obstruction_arcs(state,reference,arm_reference,snapshot,now,tracking)
            if result is not None or obstruction.get('obstruction_side_blocked'):
                return result, obstruction
        else:
            self._obstruction_side = None
        # First test continuing nominal base progress while changing only the
        # arm. Broader base maneuvers are generated if this set is infeasible.
        us,labels=self.proposals(state,reference,arm_reference,[(1.,0.)],tracking=tracking)
        cost,valid,gaps,states = self.evaluate(state,us,reference,arm_reference,snapshot,now,tracking=tracking)
        self.record_visual_rollouts(states, valid, reset=True)
        external_gaps=self.last_external_gaps.copy()
        intervention=not valid[0] or external_gaps[0]<.12
        if not intervention:
            self.previous=us[0].copy()
            return (us[0],states[0]),{'feasible':int(valid.sum()),'candidates':len(us),
                'cost':float(cost[0]),'min_gap':float(gaps[0]),'external_min_gap':float(external_gaps[0]),
                'arm_motion':float(np.linalg.norm(states[0,-1,5:11]-state[5:11])),
                'intervention':False,'mode':'nominal', **({'base_obstruction_search':obstruction} if obstruction else {})}
        arm_only = bool(np.any(valid))
        mode = 'arm_only' if arm_only else 'whole_body_fallback'
        if not arm_only:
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
        ids = np.flatnonzero(valid)
        # A finite posture library is not an infeasibility proof. Even if all
        # seeds fail, refine the least violating one within the same bounded
        # sampling budget. Every result still needs full collision acceptance.
        best = ids[np.argmin(cost[ids])] if len(ids) else int(np.argmax(gaps))
        seed = us[best]
        noise = np.zeros((self.random_samples,self.H,8))
        sigma = np.r_[.012,.08,np.full(6,.035)]
        # Preserve the nominal tracking sequence through random refinement,
        # not only through structured candidate generation. The base still
        # follows the reference; this does not impose a stationary base.
        if arm_only: sigma[:2] = 0.
        for k in range(self.H):
            noise[:,k] = (.75*noise[:,k-1] if k else 0.)+self.rng.normal(size=(self.random_samples,8))*sigma
        if not self.enabled:noise[:,:,2:] = 0.
        extras = seed[None,:,:]+noise
        if len(extras):
            ec,ev,eg,es = self.evaluate(state,extras,reference,arm_reference,snapshot,now,tracking=tracking)
            self.record_visual_rollouts(es, ev)
        else:
            ec=eg=np.empty(0);ev=np.empty(0,dtype=bool);es=np.empty((0,self.H+1,17))
        diagnostics.update(random_valid=ev.tolist(), random_gaps=eg.tolist())
        if not len(ids) and not np.any(ev):
            return None,dict(diagnostics,feasible=0,candidates=len(us)+len(extras),
                             min_gap=float(max(np.max(gaps),np.max(eg) if len(eg) else -np.inf)),mode=mode)
        same = [i for i in ids if labels[i] == labels[best]]
        pool = np.concatenate([us[same],extras[ev]])
        pc = np.r_[cost[same],ec[ev]]
        w = np.exp(-(pc-pc.min())/.15);w/=w.sum()
        mean = np.sum(pool*w[:,None,None],axis=0)
        if arm_only: mean[:,:2] = seed[:,:2]
        mc,mv,mg,ms = self.evaluate(state,mean[None],reference,arm_reference,snapshot,now,tracking=tracking)
        self.record_visual_rollouts(ms, mv)
        incumbent=min(cost[best] if len(ids) else np.inf,ec[ev].min() if np.any(ev) else np.inf)
        if mv[0] and mc[0] <= incumbent+.03:
            selected,score,gap,prediction = mean,mc[0],mg[0],ms[0]
        elif np.any(ev) and (not len(ids) or ec[ev].min()<cost[best]):
            eids=np.flatnonzero(ev);e=eids[np.argmin(ec[eids])]
            selected,score,gap,prediction = extras[e],ec[e],eg[e],es[e]
        else:
            selected,score,gap,prediction = us[best],cost[best],gaps[best],states[best]
        self.previous = selected.copy()
        return (selected,prediction),dict(diagnostics,**{'feasible':int(valid.sum()+ev.sum()),'candidates':int(len(us)+len(extras)+1),
            'cost':float(score),'min_gap':float(gap),'arm_motion':float(np.linalg.norm(prediction[-1,5:11]-state[5:11])),
            'intervention':True,'mode':mode})

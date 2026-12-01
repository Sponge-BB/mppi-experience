#!/usr/bin/python3
"""Simulation-only box geometry and motion triggers; never control inputs."""
from copy import deepcopy
import math

import numpy as np


SCENES = ('empty', 'arm_box', 'head_on', 'arm_head_on', 'multi_crossing')


def actors_in(frame):
    """Legacy single-box scenes expose a dict; independent boxes expose a list."""
    if frame is None:
        return ()
    return (frame,) if isinstance(frame, dict) else frame


def box_gaps(spheres, actor):
    """Signed distance from physical spheres to the same solid AABB we render."""
    spheres = np.asarray(spheres, dtype=float)
    if actor is None:
        return np.full(len(spheres), np.inf)
    center, half = np.asarray(actor['center']), .5*np.asarray(actor['size'])
    delta = np.abs(spheres[:, :3]-center)-half
    return (np.linalg.norm(np.maximum(delta, 0.), axis=1)
            + np.minimum(np.max(delta, axis=1), 0.)-spheres[:, 3])


def box_points(actor, spacing=.05):
    if actor is None:
        return np.empty((0, 3), dtype=np.float32)
    center, size = np.asarray(actor['center']), np.asarray(actor['size'])
    axes = [np.linspace(c-s/2., c+s/2., max(2, int(math.ceil(s/spacing))+1))
            for c, s in zip(center, size)]
    faces = []
    for fixed in range(3):
        other = [i for i in range(3) if i != fixed]
        a, b = np.meshgrid(axes[other[0]], axes[other[1]], indexing='ij')
        for edge in (axes[fixed][0], axes[fixed][-1]):
            points = np.empty((a.size, 3))
            points[:, fixed] = edge
            points[:, other[0]], points[:, other[1]] = a.ravel(), b.ravel()
            faces.append(points)
    return np.unique(np.vstack(faces), axis=0).astype(np.float32)


def box_occludes(points, origin, actor):
    """Ray/AABB slab intersection before endpoint, including finite box height."""
    points = np.asarray(points, dtype=float)
    if actor is None or not len(points):
        return np.zeros(len(points), dtype=bool)
    center, half = np.asarray(actor['center']), .5*np.asarray(actor['size'])
    direction = points-origin
    entry, leave = np.zeros(len(points)), np.ones(len(points))
    hit = np.ones(len(points), dtype=bool)
    for axis in range(3):
        moving = np.abs(direction[:, axis]) > 1e-12
        hit &= moving | ((origin[axis] >= center[axis]-half[axis])
                         & (origin[axis] <= center[axis]+half[axis]))
        first, last = np.full(len(points), -np.inf), np.full(len(points), np.inf)
        a = (center[axis]-half[axis]-origin[axis])/direction[moving, axis]
        b = (center[axis]+half[axis]-origin[axis])/direction[moving, axis]
        first[moving], last[moving] = np.minimum(a, b), np.maximum(a, b)
        entry, leave = np.maximum(entry, first), np.minimum(leave, last)
    tolerance = 1e-5/np.maximum(np.linalg.norm(direction, axis=1), 1e-12)
    return hit & (leave >= entry) & (leave > 0.) & (entry < 1.-tolerance)


def world_points_in_lidar(points, state, lidar_offset, base_z, base_from_lidar=None):
    """Return points in the optical frame and the ray origin in world coordinates."""
    c, s = math.cos(state[2]), math.sin(state[2])
    world_from_base = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    base = np.array([state[0], state[1], base_z])
    origin = base + world_from_base @ lidar_offset
    # Row-vector multiplication by R is the inverse of the TF rotation R.
    local = (points - base) @ world_from_base - lidar_offset
    if base_from_lidar is not None:
        local = local @ base_from_lidar
    return local, origin


def sensed_cloud(static_points, actor, state, lidar_offset, base_z, sensor_model, base_from_lidar=None):
    """Synthetic measured points; ideal is explicitly complete visibility."""
    actors = actors_in(actor)
    surfaces = [box_points(box) for box in actors]
    points = np.concatenate([static_points, *surfaces])
    local, origin = world_points_in_lidar(points, state, lidar_offset, base_z, base_from_lidar)
    visible = np.ones(len(points), dtype=bool)
    if sensor_model == 'mid360':
        distance = np.linalg.norm(local, axis=1)
        elevation = np.rad2deg(np.arctan2(local[:, 2], np.hypot(local[:, 0], local[:, 1])))
        visible = (distance >= .1) & (elevation >= -7.) & (elevation <= 52.)
        for box in actors:
            visible[visible] &= ~box_occludes(points[visible], origin, box)
    elif sensor_model != 'ideal':
        raise ValueError('unknown simulation sensor model')
    counts = {}
    start = len(static_points)
    for box, surface in zip(actors, surfaces):
        stop = start+len(surface)
        counts[str(box['id'])] = int(visible[start:stop].sum())
        start = stop
    return local[visible].astype(np.float32), dict(sensor_model=sensor_model,
        actor_present=bool(actors), actor_sampled_points=len(points)-len(static_points),
        actor_visible_points=int(visible[len(static_points):].sum()),
        actor_visible_by_id=counts,
        static_visible_points=int(visible[:len(static_points)].sum()))


class SceneTimeline:
    """One reproducible episode, triggered by actual motion after a real goal."""
    def __init__(self, scene):
        if scene not in SCENES:
            raise ValueError('unknown dynamic RViz scene')
        self.scene, self.motion_anchor = scene, None
        self.previous_xy = self.heading = None
        self.forward_distance = 0.
        self.appearance_time = None
        self.initial_actor = None
        self.placement = None

    def update_motion(self, state, now, has_goal):
        xy = np.asarray(state[:2], dtype=float)
        if not has_goal:
            self.previous_xy = xy.copy()
            return
        if self.heading is None:
            self.heading = np.array([math.cos(state[2]), math.sin(state[2])])
        if self.previous_xy is not None:
            self.forward_distance += max(0., float((xy-self.previous_xy) @ self.heading))
        self.previous_xy = xy.copy()
        if self.motion_anchor is None and self.forward_distance >= .1 and state[3] > .03:
            self.motion_anchor = float(now)

    def activate(self, model, state, now):
        """Called only at synthetic sensor-frame generation, after integration."""
        if (self.scene == 'empty' or self.appearance_time is not None
                or self.motion_anchor is None or now-self.motion_anchor < 2.):
            return False
        heading = np.array([math.cos(state[2]), math.sin(state[2])])
        if self.scene in ('arm_box', 'arm_head_on'):
            arm = model.arm_spheres(state[5:11], state[:3])
            index = int(np.argmax(arm[:, :2] @ heading+arm[:, 3]))
            size = np.array([.30, .50, .25])
            support = float(np.abs(heading) @ (size[:2]/2.))
            center_xy = arm[index, :2]+heading*(arm[index, 3]+1.+support)
            center = [*center_xy, 1.175]
            speed = .10 if self.scene == 'arm_head_on' else 0.
            velocity = [-speed*heading[0], -speed*heading[1], 0.]
            self.placement = dict(front_gap_m=1., arm_front_sphere=index,
                closing_obstacle_speed_mps=speed,
                appearance_base_pose=state[:3].tolist(), appearance_q=state[5:11].tolist())
        elif self.scene == 'head_on':
            size = np.array([.40, .40, 1.45])
            center = [*(state[:2]+2.2*heading), .8]
            velocity = [-.18*heading[0], -.18*heading[1], 0.]
            self.placement = dict(appearance_base_pose=state[:3].tolist(),
                                  initial_center_distance_m=2.2, speed_mps=.18)
        else:
            # World coordinates are fixed at appearance. Opposing, left-to-right
            # and right-to-left diagonal traffic each cross the nominal path.
            left = np.array([-heading[1], heading[0]])
            self.initial_actor = []
            for ident, fwd, side, vf, vs in (
                    (1, 2.20, 0., -.18, 0.),
                    (2, .95, 1.05, 0., -.21),
                    (3, 2.35, -1.55, -.06, .17)):
                xy = state[:2] + fwd*heading + side*left
                vel = vf*heading + vs*left
                self.initial_actor.append(dict(id=ident, shape='aabb',
                    center=[float(xy[0]), float(xy[1]), .8], size=[.4, .4, 1.45],
                    velocity=[float(vel[0]), float(vel[1]), 0.]))
            self.placement = dict(appearance_base_pose=state[:3].tolist(),
                motion_basis='heading and left axes at appearance; then constant world velocity')
        if self.initial_actor is None:
            self.initial_actor = dict(id=1, shape='aabb', center=list(map(float, center)),
                size=size.tolist(), velocity=list(map(float, velocity)))
        self.appearance_time = float(now)
        return True

    def actor_at(self, now, arena=None):
        if self.initial_actor is None:
            return None
        frame = deepcopy(self.initial_actor)
        active = []
        elapsed = max(0., now-self.appearance_time)
        for box in actors_in(frame):
            center = np.asarray(box['center']) + elapsed*np.asarray(box['velocity'])
            # Once a moving obstacle fully exits the arena it no longer produces
            # synthetic returns. Existing single-obstacle trials keep their setup.
            if arena is not None and self.scene in ('arm_head_on', 'multi_crossing'):
                if np.any(np.abs(center[:2])-.5*np.asarray(box['size'][:2]) > arena):
                    continue
            box['center'] = center.tolist()
            active.append(box)
        if not active:
            return None
        return active if isinstance(frame, list) else active[0]


def arm_box_witness(model, state, actor):
    """Sampled straight-path geometry, saved only as evidence, never a target."""
    heading = np.array([math.cos(state[2]), math.sin(state[2])])
    distance = max(0., float((np.asarray(actor['center'][:2])-state[:2]) @ heading))+.8
    poses = np.tile(state[:3], (81, 1))
    poses[:, :2] += np.linspace(0., distance, len(poses))[:, None]*heading
    fixed_n = len(model.fixed_spheres)
    retract = np.deg2rad([0., 140., -60., 0., 15., 0.])
    result = dict(scope='sampled geometric witness only; never passed to controllers')
    for label, q in [('appearance', state[5:11]), ('retract', retract)]:
        bodies = model.body_spheres(np.broadcast_to(q, (len(poses), 6)), poses)
        gaps = np.stack([box_gaps(body, actor) for body in bodies])
        result[label] = dict(fixed_min_gap_m=float(gaps[:, :fixed_n].min()),
            arm_min_gap_m=float(gaps[:, fixed_n:].min()), configuration_valid=bool(model.check(q)['valid']))
    result['arm_only_geometry_available'] = bool(
        result['appearance']['fixed_min_gap_m'] > .05
        and result['appearance']['arm_min_gap_m'] < 0.
        and result['retract']['arm_min_gap_m'] > .05
        and result['retract']['configuration_valid'])
    return result

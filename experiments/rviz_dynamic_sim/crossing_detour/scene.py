"""One transverse cart on an open floor. Its motion is independent of robot commands."""
from dynamic_rviz_scene import SceneTimeline
import rospy


class CrossingCart(SceneTimeline):
    def __init__(self, scene):
        super().__init__('head_on')
        self.scene = scene
        self.params = rospy.get_param('~cart')
        self.x = None

    def activate(self, model, state, now):
        if self.appearance_time is not None:
            return False
        if self.params['onset'] == 'moving' and (self.motion_anchor is None or now-self.motion_anchor < self.params.get('delay', 2.)):
            return False
        self.appearance_time = float(now)
        self.x = float(state[0]) + self.params['offset_x']
        self.placement = dict(self.params, fixed_world_x_m=self.x, appearance_base_pose=state[:3].tolist())
        return True

    def actor_at(self, now, arena=None):
        if self.appearance_time is None:
            return None
        p = self.params
        t = max(0., now - self.appearance_time)
        v0, v1 = p['entry_speed'], p['cruise_speed']
        ramp = p['ramp_time']
        s = min(ramp, max(0., t - p['entry_time']))
        a = (v1 - v0) / ramp
        y = (p['start_y'] + v0 * min(t, p['entry_time']) + v0*s + .5*a*s*s
             + v1*max(0., t - p['entry_time'] - ramp))
        if y - p['length_y']/2. > 3.0:
            return None
        return dict(id=1, shape='aabb', center=[self.x, p.get('direction', 1)*y, p['height']/2.],
                    size=[p['width_x'], p['length_y'], p['height']],
                    velocity=[0., p.get('direction', 1)*(v0+a*s), 0.])

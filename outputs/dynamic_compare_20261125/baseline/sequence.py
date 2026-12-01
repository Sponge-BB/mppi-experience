"""Paired replay of the recorded approaching pair and subsequent crossing.

World origins and motion equations come from rviz_report_sequence/trial.
All controllers see the same route for each actor after the shared motion trigger.
"""
from dynamic_rviz_scene import SceneTimeline


class SequentialTraffic(SceneTimeline):
    def __init__(self, scene):
        super().__init__('head_on')
        self.scene = scene

    def activate(self, model, state, now):
        if self.appearance_time is not None or self.motion_anchor is None:
            return False
        if now - self.motion_anchor < 2.0:
            return False
        self.appearance_time = float(now)
        self.placement = dict(
            appearance_base_pose=state[:3].tolist(),
            source='outputs/rviz_report_sequence/trial',
            second_phase_delay_s=7.6, crossing_world_x_m=2.67)
        return True

    @staticmethod
    def body(ident, x, y, vx, vy):
        return dict(id=ident, shape='aabb', center=[x, y, .78],
                    size=[.36, .36, 1.56], velocity=[vx, vy, 0.])

    def actor_at(self, now, arena=None):
        if self.appearance_time is None:
            return None
        t = max(0.0, float(now) - self.appearance_time)
        actors = []
        for ident, x_start, y_start in ((1, 2.772513512811219, .06),
                                        (2, 2.922513512811219, .70)):
            x = x_start - .19 * min(t, 2.8)
            y = y_start + .68 * max(0.0, t - 2.8)
            if y < 2.7:
                vx, vy = (-.19, 0.0) if t <= 2.8 else (0.0, .68)
                actors.append(self.body(ident, x, y, vx, vy))
        after_crossing_start = t - 7.6
        if after_crossing_start >= -1e-10:
            y = -1.04 + .44 * max(0.0, after_crossing_start)
            if y < 2.75:
                actors.append(self.body(3, 2.67, y, 0.0, .44))
        return actors or None

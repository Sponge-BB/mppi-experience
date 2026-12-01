#!/usr/bin/python3
"""Vehicle-profile diagnostic: a low obstacle revealed at low speed, then withdrawn."""
import hashlib
import json
import math
from pathlib import Path
import shlex
import sys
import xml.etree.ElementTree as ET

import run_vehicle_pedestrian as vehicle
import numpy as np
import yaml
from dynamic_rviz_scene import SceneTimeline

SCENE = 'near_stop_withdraw'
SIZE = [.22, .50, .30]
GAP = .105
HOLD = 2.5
SPEED = .70


class NearStopTimeline(SceneTimeline):
    def __init__(self, _scene):
        super().__init__('head_on')
        self.scene = SCENE

    def update_motion(self, state, now, has_goal):
        super().update_motion(state, now, has_goal)
        if self.motion_anchor is None and has_goal and state[3] >= .035:
            self.motion_anchor = float(now)

    def activate(self, model, state, now):
        if self.appearance_time is not None or self.motion_anchor is None:
            return False
        # The first visible synthetic frame is anchored to this one measured
        # starting pose. The obstacle then follows a fixed world-space path.
        spheres = model.body_spheres(state[5:11], state[:3])[:len(model.fixed_spheres)]
        front = float(np.max(spheres[:,0]+spheres[:,3]))
        self.initial_actor = dict(id=1, shape='aabb', size=SIZE,
                                  center=[front+GAP+SIZE[0]/2, float(state[1]), .20])
        self.appearance_time = float(now)
        self.placement = dict(appearance_base_pose=state[:3].tolist(), measured_speed_m_s=float(state[3]),
                              positive_x_initial_front_gap_m=GAP, hold_s=HOLD, departure_m_s=SPEED)
        return True

    def actor_at(self, now, arena=None):
        if self.appearance_time is None:
            return None
        elapsed = max(0., now-self.appearance_time)
        x,y,z = self.initial_actor['center']
        offset = SPEED*max(0.,elapsed-HOLD)
        if arena is not None and y+offset-SIZE[1]/2 > float(arena[1]):
            return None
        return dict(self.initial_actor, center=[x,y+offset,z],
                    velocity=[0., SPEED if elapsed >= HOLD else 0., 0.])


def main():
    original_prepare = vehicle.prepare

    def prepare_near_stop(args, view, baseline, fixture, hold):
        if fixture != 'pedestrian' or hold != 4. or not math.isclose(args.goal_x,3.):
            raise ValueError('near_stop uses the standard +X 3 m goal and its fixed withdrawal schedule')
        out = original_prepare(args, view, baseline, fixture, hold)
        params_path = out/'parameters.yaml'
        params = yaml.safe_load(params_path.read_text())
        params['/dynamic_rviz_simulator/scene'] = SCENE
        params.pop('/dynamic_rviz_simulator/pedestrian_hold_s', None)
        params_path.write_text(yaml.safe_dump(params))
        launch = ET.parse(out/'trial.launch')
        node = next(n for n in launch.getroot().findall('node') if n.get('name') == 'dynamic_rviz_simulator')
        node.set('launch-prefix', '/usr/bin/python3 -B '+shlex.quote(str(Path(__file__).resolve()))+' --plant')
        launch.write(out/'trial.launch',encoding='unicode')
        meta = out/'experiment.json'
        info = json.loads(meta.read_text())
        info.update(scene=SCENE,pedestrian_hold_s=None, fixture_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    fixture=dict(size_m=SIZE,initial_base_front_gap_m=GAP,height_center_m=.20,
                                 first_forward_speed_trigger_m_s=.035,hold_s=HOLD,withdrawal_speed_m_s=SPEED,
                                 sensor_input='same delayed MID360 geometric field-of-view/occlusion cloud'))
        meta.write_text(json.dumps(info,indent=2)+'\n')
        return out

    vehicle.prepare = prepare_near_stop
    vehicle.main()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--plant']:
        del sys.argv[1:3]
        import dynamic_rviz_simulator
        dynamic_rviz_simulator.SceneTimeline = NearStopTimeline
        vehicle.plant()
    else:
        main()

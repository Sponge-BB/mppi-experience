"""One orthogonal constant-speed crossing on a private numerical-plant ROS graph."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET
import yaml

ROOT = Path('/home/h/remani_ws')
sys.path.insert(0, str(ROOT/'experiments/rviz_dynamic_sim/results/overnight_20261123_2308'))
import run_vehicle_pedestrian as vehicle
from dynamic_rviz_scene import SceneTimeline

class SingleCrossing(SceneTimeline):
    def __init__(self, scene):
        super().__init__('head_on')
        self.scene = scene
        self.x = None

    def activate(self, model, state, now):
        if self.appearance_time is not None or self.motion_anchor is None or now-self.motion_anchor < 2.0:
            return False
        self.appearance_time = float(now)
        self.x = float(state[0] + 1.48)
        self.placement = dict(appearance_base_pose=state[:3].tolist(), fixed_world_x_m=self.x,
                              y_initial_m=-1.75, lateral_speed_mps=.42, stops_forever_at_y_m=0.0,
                              description='One actor travels along +Y, then stops at y=0 and remains physically present.')
        return True

    def actor_at(self, now, arena=None):
        if self.appearance_time is None:
            return None
        y = -1.75 + .42 * max(0.,now-self.appearance_time)
        moving = y < 0.0
        y = min(y, 0.0)
        return dict(id=1, shape='aabb', center=[self.x, float(y), .78], size=[.38,.38,1.56],velocity=[0., .42 if moving else 0., 0.])

original_prepare = vehicle.prepare
def prepare(args, view, baseline, fixture, pedestrian_hold, predict):
    out = original_prepare(args, view, baseline, fixture, pedestrian_hold, predict)
    scene = 'single_transverse_crossing'
    params = yaml.safe_load((out/'parameters.yaml').read_text())
    params['/dynamic_rviz_simulator/scene'] = scene
    (out/'parameters.yaml').write_text(yaml.safe_dump(params))
    launch = ET.parse(out/'trial.launch')
    sim = next(n for n in launch.getroot().findall('node') if n.attrib.get('name')=='dynamic_rviz_simulator')
    sim.set('launch-prefix', '/usr/bin/python3 -B '+str(Path(__file__).resolve())+' --plant')
    launch.write(out/'trial.launch', encoding='unicode')
    info=json.loads((out/'experiment.json').read_text())
    info.update(scene=scene, actors=1, obstacle_course='constant x and z, increasing y from -1.75 to 0 m, then holding')
    (out/'experiment.json').write_text(json.dumps(info, indent=2)+'\n')
    return out

if __name__ == '__main__':
    if '--plant' in sys.argv[1:]:
        import dynamic_rviz_simulator
        dynamic_rviz_simulator.SceneTimeline=SingleCrossing
        del sys.argv[1:3]
        vehicle.plant()
    else:
        vehicle.prepare=prepare
        vehicle.main()

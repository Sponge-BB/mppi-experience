#!/usr/bin/python3
"""One straight oncoming obstacle passing the measured vehicle."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import yaml
import numpy as np

root = Path('/home/h/remani_ws')
sys.path.insert(0, str(root/'experiments/rviz_dynamic_sim/results/overnight_20261123_2308'))
import run_vehicle_pedestrian as vehicle
from dynamic_rviz_scene import SceneTimeline

class StraightOncoming(SceneTimeline):
    def __init__(self, scene):
        super().__init__('head_on')
        self.scene = scene
        self.cross_x = None
        self.cross_time = None
        self.anchor_x = None
        self.anchor_y = None

    def activate(self, model, state, now):
        if self.motion_anchor is None or now-self.motion_anchor < 2.:
            return False
        if self.appearance_time is None:
            self.appearance_time = float(now)
            self.anchor_x, self.anchor_y = map(float, state[:2])
            self.placement = dict(appearance_base_pose=state[:3].tolist(), 
                design='Two obstacles both walk with constant negative x velocity, staggered by 0.64m along x and 0.605m across y, throughout the remaining simulation.')
            return True
        return False

    @staticmethod
    def body(ident, x, y, vx, vy):
        return dict(id=ident, shape='aabb', center=[x, y, .78], 
                    size=[.32, .32, 1.56], velocity=[vx, vy, 0.])

    def actor_at(self, now, arena=None):
        if self.appearance_time is None:
            return None
        t = max(0., now-self.appearance_time)
        return [self.body(1, self.anchor_x + 2.5 - .16*t, self.anchor_y + .515, -.16, 0.),
                self.body(2, self.anchor_x + 3.14 - .16*t, self.anchor_y + 1.12, -.16, 0.)]


original_prepare = vehicle.prepare
def prepare(*args, **kwargs):
    out = original_prepare(*args, **kwargs)
    params = yaml.safe_load((out/'parameters.yaml').read_text())
    params['/dynamic_rviz_simulator/scene'] = 'straight_oncoming_pass'
    (out/'parameters.yaml').write_text(yaml.safe_dump(params))
    launch = ET.parse(out/'trial.launch')
    nodes = launch.getroot().findall('node')
    simulator = next(n for n in nodes if n.get('name') == 'dynamic_rviz_simulator')
    simulator.set('launch-prefix', '/usr/bin/python3 -B ' + str(Path(__file__).resolve()) + ' --plant')
    topics = ('/clock /tf /tf_static /sim/odom /sim/urdf_joint_states /sim/obstacle_marker '
              '/sim/measured_path /sim/static_cloud /sim/scene_status /planning/trajectory '
              '/remani_planner_node/global_traj /remani_planner_node/optimal_waypoints '
              '/remani_planner_node/goal_point /mppi/predicted_base /mppi/status')
    bag = ET.SubElement(launch.getroot(), 'node', pkg='rosbag', type='record', name='report_geometry_recorder',
                        args='--lz4 -O '+str(out/'geometry.bag')+' '+topics, output='log')
    ET.SubElement(bag, 'env',name='ROS_MASTER_URI',value='http://127.0.0.1:11466')
    launch.write(out/'trial.launch', encoding='unicode')
    info = json.loads((out/'experiment.json').read_text())
    info['scene']='straight_oncoming_pass'
    info['traffic_sequence']=['both objects walk along -X and continue beyond the robot without changing course']
    (out/'experiment.json').write_text(json.dumps(info,indent=2)+'\n')
    return out

if __name__ == '__main__':
    if '--plant' in sys.argv[1:]:
        import dynamic_rviz_simulator
        dynamic_rviz_simulator.SceneTimeline = StraightOncoming
        del sys.argv[1:3]
        vehicle.plant()
    else:
        vehicle.prepare = prepare
        vehicle.main()

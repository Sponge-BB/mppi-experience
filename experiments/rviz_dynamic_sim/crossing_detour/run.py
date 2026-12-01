#!/usr/bin/python3
"""Run the project planner and MPPI unchanged against a single numerical crossing cart."""
import argparse
import json
import math
from pathlib import Path
import shlex
import sys
import xml.etree.ElementTree as ET

import yaml

HERE = Path(__file__).resolve().parent
WS = HERE.parents[2]
SUITE = WS/'outputs/dynamic_compare_20261125/baseline'
sys.path.insert(0, str(SUITE))
import run_scene as suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--duration', type=float, default=60.)
    parser.add_argument('--goal-x', type=float, default=3.2,
                        help='forward goal in metres, validated by the arena runner')
    parser.add_argument('--direction', type=int, choices=[-1,1], default=1,
                        help='sign of world lateral motion; start-y is specified before mirroring')
    parser.add_argument('--onset', choices=['moving','initial'], default='moving')
    for name,default in dict(delay=.30,offset_x=1.84,start_y=-.89,entry_speed=.40,cruise_speed=.035,
                             entry_time=2.95,ramp_time=.70,width_x=.42,length_y=1.22,height=.52).items():
        parser.add_argument('--'+name.replace('_','-'), type=float, default=default)
    parser.add_argument('--mppi-detour-prefix', action='store_true')
    args=parser.parse_args()
    spec=vars(args).copy()
    out=spec.pop('out').resolve()
    duration=spec.pop('duration')
    goal_x=spec.pop('goal_x')
    prefix=spec.pop('mppi_detour_prefix')
    numeric=[v for v in spec.values() if isinstance(v,float)]
    if not all(math.isfinite(v) for v in numeric+[duration]) or min(duration,spec['offset_x'],
            spec['entry_speed'],spec['cruise_speed'],spec['width_x'],spec['height'],spec['ramp_time'],spec['length_y'])<=0 or min(spec['entry_time'],spec['delay'])<0:
        parser.error('Invalid cart geometry, timing, or velocity')
    original=suite.prepare_for

    def prepare_cart(*parameters):
        folder=original(*parameters)
        params_path=folder/'parameters.yaml'
        params=yaml.safe_load(params_path.read_text())
        params['/dynamic_rviz_simulator/scene']='moving_transverse_cart'
        params['/dynamic_rviz_simulator/cart']=spec
        params['/remani_planner_node/mppi/use_detour_prefix']=prefix
        params_path.write_text(yaml.safe_dump(params))
        launch=ET.parse(folder/'trial.launch')
        sim=next(n for n in launch.getroot().findall('node') if n.get('name')=='dynamic_rviz_simulator')
        sim.set('launch-prefix',shlex.join([sys.executable,'-B',str(HERE/'run.py'),'--plant']))
        launch.write(folder/'trial.launch',encoding='unicode')
        info=json.loads((folder/'experiment.json').read_text())
        info.update(use_mppi_detour_prefix=prefix,scene='moving_transverse_cart',actors=1,cart=spec,goal_x_m=goal_x,
                    cart_fixture_sha256={n:suite.sha(HERE/n) for n in ('scene.py','run.py','run.sh')})
        suite.save(folder/'experiment.json',info)
        return folder

    # The comparison suite sets a 3 m goal before invoking the standard vehicle CLI.
    # Forward this scene's goal through that same CLI, including its arena bounds check.
    vehicle_main = suite.vehicle.main
    def run_vehicle():
        sys.argv[sys.argv.index('--goal-x') + 1] = str(goal_x)
        vehicle_main()

    suite.vehicle.main = run_vehicle
    suite.planning_record.TOPICS.extend(['/dynamic_points','/sim/cloud','/planning/mppi_detour_prefix','/planning/mppi_refresh_request'])
    suite.prepare_for=prepare_cart
    sys.argv[1:]=['--group','mppi','--scene','crossing','--out',str(out),'--duration',str(duration)]
    suite.main()


if __name__ == '__main__':
    if sys.argv[1:2]==['--plant']:
        import dynamic_rviz_simulator
        from scene import CrossingCart
        dynamic_rviz_simulator.SceneTimeline=CrossingCart
        del sys.argv[1:3]
        suite.vehicle.plant()
    else:
        main()

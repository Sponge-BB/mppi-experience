#!/usr/bin/python3
"""Replay a repeatable crossing person in the isolated vehicle-profile numerical graph."""
import inspect
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / 'src/mm_remani/scripts'
sys.path.insert(0, str(SCRIPTS))
CAPTURE = ROOT / 'experiments/online_remani_validation/results/real_dynamic_20261123-210530/live_default_graph_params.json'
SCENE = 'pedestrian_enter_wait_leave'
BASELINE = ROOT / 'rollback/20261123-231221-before-overnight-avoidance/files'
EXECUTABLES = {'remani_planner_node':'devel/lib/remani_planner/remani_planner_node',
               'mm_controller_node':'devel/lib/mm_controller/mm_controller_node',
               'whole_body_mppi':'src/mm_remani/scripts/whole_body_mppi.py'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exec_node(mode, role, out, ros_arguments):
    if mode not in ('current','baseline') or role not in EXECUTABLES:
        raise ValueError('unknown experiment binary')
    source = BASELINE if mode=='baseline' else ROOT
    target = source / EXECUTABLES[role]
    digest = sha(target)
    expected = json.loads((out/'experiment.json').read_text())['artifact_sha256']
    checked = {EXECUTABLES[role]:digest}
    if role=='whole_body_mppi':
        checked.update({str(f.relative_to(source)):sha(f) for f in sorted((target.parent/'mppi').glob('*.py'))})
    if any(expected.get(k)!=v for k,v in checked.items()):
        raise RuntimeError('simulation artifact changed since preparation')
    (out/(role+'_executed.json')).write_text(json.dumps(dict(path=str(target),sha256=digest,checked=checked),indent=2)+'\n')
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    os.execv(str(target), [str(target)]+ros_arguments)


def plant():
    import rosgraph
    import rospy
    from urllib.parse import urlparse
    import dynamic_rviz_simulator as sim
    from dynamic_rviz_scene import SceneTimeline

    class Pedestrian(SceneTimeline):
        def __init__(self, unused_scene):
            super().__init__('head_on')
            self.scene = SCENE

        def activate(self, model, state, now):
            if self.appearance_time is not None or self.motion_anchor is None or now-self.motion_anchor < 2.:
                return False
            self.appearance_time = float(now)
            self.placement = dict(world_x_m=1.95, entry_y_m=.95, lane_y_m=0., entry_speed_mps=.5,
                                  hold_s=4., departure_speed_mps=.65, exit_y_m=3.25,
                                  geometry_m=[.4, .4, 1.60], appearance_base_pose=state[:3].tolist())
            return True

        def actor_at(self, now, arena=None):
            if self.appearance_time is None:
                return None
            elapsed = max(0., now-self.appearance_time)
            if elapsed < 1.9:
                y, vy = .95-.5*elapsed, -.5
            elif elapsed < 5.9:
                y, vy = 0., 0.
            else:
                y, vy = .65*(elapsed-5.9), .65
                if y >= 3.25:
                    return None
            return dict(id=1, shape='aabb', center=[1.95,y,.80], size=[.4,.4,1.60], velocity=[0.,vy,0.])

    master = urlparse(rosgraph.get_master_uri())
    if master.hostname != '127.0.0.1' or master.port != 11466:
        raise RuntimeError('expected isolated loopback simulation master')
    rospy.init_node('dynamic_rviz_simulator')
    if rospy.get_param('/use_sim_time', False) is not True:
        raise RuntimeError('expected /use_sim_time')
    sim.SceneTimeline = Pedestrian
    sim.DynamicRvizSimulator().run()


def flattened(prefix, values):
    for key, value in values.items():
        full = prefix + '/' + key
        if isinstance(value, dict):
            yield from flattened(full, value)
        else:
            yield full, value


def prepare(args, view, baseline):
    import roslaunch
    import yaml

    out = view.prepare_view(args)
    saved = json.loads(CAPTURE.read_text())['params']
    source = BASELINE if baseline else ROOT
    mode = 'baseline' if baseline else 'current'
    native_launch = source/'src/mm_remani/launch/exp0_real.launch'
    if baseline:
        # The rollback is a file overlay, not an independently discoverable catkin
        # workspace. Resolve its own nested launch/config inputs in a trial-local
        # copy, while other packages continue using their installed resources.
        original = native_launch.parent
        copied = out/'baseline_launch'
        copied.mkdir()
        for f in original.iterdir():
            if f.suffix in ('.xml','.launch'):
                content = f.read_text().replace('$(find mm_remani)/launch/',str(copied)+'/')
                content = content.replace('$(find mm_remani)/config/',str(original.parent/'config')+'/')
                (copied/f.name).write_text(content)
        native_launch = copied/native_launch.name
    config = roslaunch.ROSLaunchConfig()
    roslaunch.XmlLoader().load(str(native_launch), config, verbose=False)
    params = yaml.safe_load((out/'parameters.yaml').read_text())
    changed_from_capture = {}
    for node in ('remani_planner_node', 'mm_controller_node', 'whole_body_mppi'):
        for key, captured_value in flattened('/'+node, saved[node]):
            # Production forbids the native hardware startup sequence with a simulated plant.
            if key == '/whole_body_mppi/native_arm_startup':
                continue
            param = config.params.get(key)
            value = captured_value if param is None else param.value
            params[key] = value
            if value != captured_value:
                changed_from_capture[key] = dict(capture=captured_value, current_launch=value)
    for key in ('arm_velocity','arm_acceleration'):
        params['/dynamic_rviz_simulator/'+key] = params['/whole_body_mppi/'+key]
    params['/dynamic_rviz_simulator/scene'] = SCENE
    params['/dynamic_rviz_simulator/initial_arm'] = [
        v*3.141592653589793/180. for v in params['/remani_planner_node/fsm/init_state'][2:]]
    planner = {k:v for k,v in params.items() if k.startswith('/remani_planner_node/')}
    params.update({'/model_vis/'+k[len('/remani_planner_node/'):]:v for k,v in planner.items()})
    assert params['/use_sim_time'] is True and params['/whole_body_mppi/simulation'] is True
    assert not any(planner['/remani_planner_node/dynamic_point_flow/'+k]
                   for k in ('enable','active_mode','active_replan','planning_overlay_enable'))
    rate, horizon = (params['/whole_body_mppi/'+k] for k in ('rate_hz','horizon'))
    assert abs(rate-20/3) < 1e-6 and horizon == 20
    (out/'parameters.yaml').write_text(yaml.safe_dump(params))
    (out/'planner_params.yaml').write_text(yaml.safe_dump(planner))
    launch = ET.parse(out/'trial.launch')
    root = launch.getroot()
    for node in root.findall('node'):
        if node.get('name') in EXECUTABLES:
            command = ['/usr/bin/python3','-B',str(Path(__file__).resolve()),'--exec-node',
                       mode,node.get('name'),str(out)]
            node.set('launch-prefix',' '.join(shlex.quote(w) for w in command))
        if node.get('name') == 'dynamic_obstacle_tracker':
            root.remove(node)
        if node.get('name') == 'dynamic_rviz_simulator':
            # roslaunch appends the original executable and remappings. The isolated
            # plant starts our timeline and preserves the ROS remap arguments.
            node.set('launch-prefix','/usr/bin/python3 -B '+shlex.quote(str(Path(__file__).resolve()))+' --plant')
    launch.write(out/'trial.launch',encoding='unicode')
    artifacts=[source/k for k in EXECUTABLES.values()]
    artifacts.extend(sorted((source/'src/mm_remani/scripts/mppi').glob('*.py')))
    artifacts.extend(sorted((source/'src/mm_remani/launch').glob('*.launch')))
    artifacts.extend(sorted((source/'src/mm_remani/launch').glob('*.xml')))
    artifacts.extend([source/('src/mm_remani/config/'+name) for name in
                      ('mppi.yaml','real_speed.yaml','mppi_shoulder_wrist_proxy.json')])
    checks={str(f.relative_to(source)):sha(f) for f in artifacts}
    if baseline:
        inventory={v[len('files/'):]:k for k,v in
                   (row.split('  ',1) for row in (BASELINE.parent/'SHA256SUMS').read_text().splitlines())}
        if any(inventory.get(k)!=v for k,v in checks.items()):
            raise RuntimeError('rollback inputs failed their recorded SHA256')
        proxy='src/mm_remani/config/mppi_shoulder_wrist_proxy.json'
        if checks[proxy]!=sha(ROOT/proxy):
            raise RuntimeError('live ROS package model differs from rollback model')
    info = json.loads((out/'experiment.json').read_text())
    info.update(scene=SCENE, variant=mode, artifact_root=str(source), artifact_sha256=checks,
                experiment_runner_sha256=sha(Path(__file__).resolve()),
                plant_sha256={f.name:sha(f) for f in [SCRIPTS/'dynamic_rviz_simulator.py',
                    SCRIPTS/'dynamic_rviz_scene.py',SCRIPTS/'standby_simulator.py']},
                captured_params=str(CAPTURE), mppi_prediction_horizon_s=horizon/rate,
                rate_hz=rate, horizon_steps=horizon, deadline_s=params['/whole_body_mppi/deadline_s'],
                current_launch_differences_from_capture=changed_from_capture,
                simulation_exceptions=['/sim command/feedback topics, numerical delayed position-servo plant and synthetic MID360 clouds',
                    'native_arm_startup=false, plant initialized at configured arm pose'],
                obstacle_information='synthetic measured cloud only; no dynamic tracker, truth input or ground-truth forecast')
    (out/'experiment.json').write_text(json.dumps(info,indent=2)+'\n')
    return out


def main():
    import run_dynamic_rviz_sim as view
    # Reuse the complete session recorder, graph limits, RViz relay and teardown.
    # Its readiness rule assumes prediction is enabled. The vehicle legitimately
    # reports dynamic_valid=0 when dynamic_enabled=0 (snapshot fields 19, 28).
    session = inspect.getsource(view.main)
    before = 'h[4]==1 and h[19]==1 and'
    if session.count(before) != 1:
        raise RuntimeError('session readiness rule changed; review vehicle parity')
    session = session.replace(before, 'h[4]==1 and h[28]==0 and h[19]==0 and')
    # Collect the closed-loop speed-limit signal and actual commanded reference
    # progress. These observations do not publish to the graph.
    anchor = "        start_pub = rospy.Publisher("
    if session.count(anchor) != 1:
        raise RuntimeError('session recorder changed; review subscriptions')
    session = session.replace(anchor, """        from geometry_msgs.msg import Vector3Stamped
        def progress(msg):
            if rospy.get_time() - last.get('progress_recorded',0) >= .1:
                record('controller_progress',[msg.vector.x,msg.vector.y,msg.vector.z])
                last['progress_recorded']=rospy.get_time()
        subscribers.extend([
            rospy.Subscriber('/planning/safety_speed_limit',Float64,lambda msg: record('safety_speed_limit',msg.data),queue_size=20),
            rospy.Subscriber('/mm_controller_node/trajectory_progress',Vector3Stamped,progress,queue_size=20)])
""" + anchor)
    baseline='--baseline' in sys.argv
    if baseline:
        sys.argv.remove('--baseline')
    env = dict(vars(view), prepare_view=lambda args: prepare(args,view,baseline))
    exec(compile(session, str(Path(__file__).resolve())+':session', 'exec'), env)
    if '--host-ip' not in sys.argv:
        sys.argv.extend(['--host-ip','127.0.0.1'])
    if '--sensor-model' not in sys.argv:
        sys.argv.extend(['--sensor-model','mid360'])
    if '--scene' not in sys.argv:
        sys.argv.extend(['--scene','head_on'])
    env['main']()


if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--exec-node':
        exec_node(sys.argv[2],sys.argv[3],Path(sys.argv[4]),sys.argv[6:])
    elif len(sys.argv)>1 and sys.argv[1]=='--plant':
        del sys.argv[1:3]
        plant()
    else:
        main()

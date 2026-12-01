#!/usr/bin/python3
"""Replay a repeatable crossing person in the isolated vehicle-profile numerical graph."""
import inspect
import argparse
import math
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
CROSSING = 'pedestrian_continue_across'
BASELINE = ROOT / 'rollback/20261123-231221-before-overnight-avoidance/files'
EXECUTABLES = {'remani_planner_node':'devel/lib/remani_planner/remani_planner_node',
               'mm_controller_node':'devel/lib/mm_controller/mm_controller_node',
               'whole_body_mppi':'src/mm_remani/scripts/whole_body_mppi.py'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


VEHICLE_REMAPS = {'/cmd_vel':'/sim/cmd_vel', '/joint_ctrl_single':'/sim/joint_ctrl_single',
                  '/piper_execution_state':'/sim/piper_execution_state',
                  '/enable_flag':'/sim/enable_flag', '/odom':'/sim/odom',
                  '/joint_states_single':'/sim/joint_states'}


def isolated_master():
    import rosgraph
    if rosgraph.get_master_uri().rstrip('/') != 'http://127.0.0.1:11466':
        raise RuntimeError('vehicle-profile execution requires the isolated loopback master')
    master = rosgraph.Master('/vehicle_trial_preflight')
    if master.getParam('/use_sim_time') is not True:
        raise RuntimeError('the numerical graph must publish simulated time')
    pubs, subs, _ = master.getSystemState()
    forbidden = ('/real_base_controller', '/piper_ctrl_single_node', '/livox_lidar_publisher')
    if any(n in forbidden for topic, nodes in pubs+subs for n in nodes):
        raise RuntimeError('a hardware node is present on the isolated graph')
    for topic, nodes in pubs+subs:
        if topic in ('/cmd_vel','/joint_ctrl_single','/enable_flag','/piper_execution_state') and nodes:
            raise RuntimeError('unremapped hardware endpoint on isolated graph: '+topic)
    return master


def exec_node(mode, role, out, ros_arguments):
    if mode not in ('current','baseline') or role not in EXECUTABLES:
        raise ValueError('unknown experiment binary')
    source = BASELINE if mode=='baseline' else ROOT
    target = source / EXECUTABLES[role]
    digest = sha(target)
    expected = json.loads((out/'experiment.json').read_text())['artifact_sha256']
    checked = {EXECUTABLES[role]:digest}
    if role=='whole_body_mppi':
        import rosgraph.names
        mapped = rosgraph.names.load_mappings(ros_arguments)
        if any(mapped.get(k) != v for k,v in VEHICLE_REMAPS.items()):
            raise RuntimeError('vehicle MPPI requires every hardware endpoint to be remapped')
        master = isolated_master()
        live = {name:master.getParam('/'+name) for name in
                ('remani_planner_node','mm_controller_node','whole_body_mppi')}
        if live['remani_planner_node']['dynamic_point_flow']['enable']:
            live['dynamic_obstacle_tracker'] = master.getParam('/dynamic_obstacle_tracker')
        if (live['whole_body_mppi']['simulation'] is not False or
                live['whole_body_mppi']['arm_position_servo'] is not False):
            raise RuntimeError('wrong MPPI code path or arm execution model')
        (out/'runtime_vehicle_params.json').write_text(json.dumps(live,indent=2)+'\n')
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
    import math
    import numpy as np
    from piper_msgs.msg import PiperExecutionState
    from standby_simulator import COMMAND_WATCHDOG
    import dynamic_rviz_simulator as sim
    from dynamic_rviz_scene import SceneTimeline

    class Pedestrian(SceneTimeline):
        def __init__(self, unused_scene):
            super().__init__('head_on')
            self.scene = rospy.get_param('~scene')
            self.hold = float(rospy.get_param('~pedestrian_hold_s', 4.))

        def activate(self, model, state, now):
            if self.appearance_time is not None or self.motion_anchor is None or now-self.motion_anchor < 2.:
                return False
            self.appearance_time = float(now)
            self.placement = dict(world_x_m=1.95, entry_y_m=.95, lane_y_m=0., entry_speed_mps=.5,
                                  hold_s=self.hold, departure_speed_mps=.65, exit_y_m=3.25,
                                  geometry_m=[.4, .4, 1.60], appearance_base_pose=state[:3].tolist())
            if self.scene == CROSSING:
                self.placement.update(hold_s=0., departure_speed_mps=.5, exit_y_m=-3.25)
            return True

        def actor_at(self, now, arena=None):
            if self.appearance_time is None:
                return None
            elapsed = max(0., now-self.appearance_time)
            if self.scene == CROSSING:
                y, vy = .95-.5*elapsed, -.5
                if y <= -3.25:
                    return None
            elif elapsed < 1.9:
                y, vy = .95-.5*elapsed, -.5
            elif elapsed < 1.9+self.hold:
                y, vy = 0., 0.
            else:
                y, vy = .65*(elapsed-(1.9+self.hold)), .65
                if y >= 3.25:
                    return None
            return dict(id=1, shape='aabb', center=[1.95,y,.80], size=[.4,.4,1.60], velocity=[0.,vy,0.])

    master = urlparse(rosgraph.get_master_uri())
    if master.hostname != '127.0.0.1' or master.port != 11466:
        raise RuntimeError('expected isolated loopback simulation master')
    rospy.init_node('dynamic_rviz_simulator')
    if rospy.get_param('/use_sim_time', False) is not True:
        raise RuntimeError('expected /use_sim_time')
    isolated_master()

    class VehiclePlant(sim.DynamicRvizSimulator):
        def __init__(self):
            super().__init__()
            self.health = rospy.Publisher('/sim/piper_execution_state', PiperExecutionState, queue_size=1)
            self.feedback_age = float(rospy.get_param('/whole_body_mppi/joint_feedback_max_age'))
            self.last_arm_source = 0.
            self.last_measured_q = self.initial_arm.copy()
            self.last_measured_stamp = 0.
            self.stop_latched = False

        def on_arm(self, message):
            stamp = message.header.stamp.to_sec()
            now = rospy.get_time()
            with self.lock:
                if (self.stop_latched or self.last_measured_stamp <= 0. or
                    not 0. <= now-self.last_measured_stamp < self.feedback_age or
                    not math.isfinite(stamp) or stamp <= self.last_arm_source or
                    not 0. <= now-stamp < COMMAND_WATCHDOG or len(message.position) != 6 or
                    tuple(message.name) != tuple('joint'+str(i) for i in range(1,7)) or
                    not np.isfinite(message.position).all() or
                    np.max(abs(self.last_measured_q-message.position)) > .03+1e-9):
                    self.command_counts['rejected'] += 1
                    return
                self.last_arm_source = stamp
            super().on_arm(message)

        def publish_state(self, stamp, z):
            with self.lock:
                self.last_measured_stamp = stamp.to_sec()
                self.last_measured_q = z[5:11].copy()
                valid = np.isfinite(z).all() and bool(np.all(z[5:11] >= self.model.lower)
                                                     and np.all(z[5:11] <= self.model.upper))
                self.stop_latched = self.stop_latched or bool(self.failure) or not valid
                ready = valid and not self.stop_latched
                active = ready and 0. <= self.t-self.joint_stamp < COMMAND_WATCHDOG and (
                    0. <= rospy.get_time()-self.last_arm_source < COMMAND_WATCHDOG)
                msg = PiperExecutionState()
                msg.header.stamp = stamp
                msg.enabled = msg.feedback_valid = bool(ready)
                msg.stop_latched, msg.command_active = self.stop_latched, bool(active)
                msg.valid_until = stamp+rospy.Duration.from_sec(self.feedback_age) if ready else rospy.Time()
            super().publish_state(stamp, z)
            self.health.publish(msg)

    if rospy.get_param('~scene') in (SCENE, CROSSING):
        sim.SceneTimeline = Pedestrian
    VehiclePlant().run()


def flattened(prefix, values):
    for key, value in values.items():
        full = prefix + '/' + key
        if isinstance(value, dict):
            yield from flattened(full, value)
        else:
            yield full, value


def prepare(args, view, baseline, fixture, pedestrian_hold, predict=False):
    import roslaunch
    import yaml

    out = view.prepare_view(args)
    saved = json.loads(CAPTURE.read_text())['params']
    source = BASELINE if baseline else ROOT
    mode = 'baseline' if baseline else 'current'
    profile = 'exp0_real_predict.launch' if predict else 'exp0_real.launch'
    native_launch = source/'src/mm_remani/launch'/profile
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
            param = config.params.get(key)
            value = captured_value if param is None else param.value
            params[key] = value
            if value != captured_value:
                changed_from_capture[key] = dict(capture=captured_value, current_launch=value)
    if predict:
        # Import optional parameters absent from the older vehicle capture, too.
        # Numerical LiDAR carries real scan coordinates in its own ROS namespace.
        for key, param in config.params.items():
            if (key in ('/whole_body_mppi/selected_prediction_each_cycle',
                        '/whole_body_mppi/hold_obstacle_endpoint_in_preview',
                        '/whole_body_mppi/bounded_obstacle_stop_retry_s',
                        '/whole_body_mppi/continue_observed_detour',
                        '/mppi_prediction_visualizer/show_obstacle_boxes') or
                    key.startswith(('/dynamic_obstacle_tracker/',
                                    '/remani_planner_node/dynamic_point_flow/',
                                    '/remani_planner_node/fsm/global_plan_dynamic_lookahead_'))):
                params[key] = param.value
        params['/dynamic_obstacle_tracker/input_topic'] = '/sim/cloud'
    # These keys are absent on the real parameter server; use the production defaults.
    params['/whole_body_mppi/simulation'] = False
    params['/whole_body_mppi/arm_position_servo'] = False
    params['/remani_planner_node/mppi/crop_half_extent'] = 2.
    params.pop('/remani_planner_node/mppi/retain_complete_snapshot', None)
    for key in ('arm_velocity','arm_acceleration'):
        params['/dynamic_rviz_simulator/'+key] = params['/whole_body_mppi/'+key]
    scene = {'pedestrian': SCENE, 'crossing': CROSSING}.get(fixture, fixture)
    params['/dynamic_rviz_simulator/scene'] = scene
    if fixture == 'pedestrian':
        params['/dynamic_rviz_simulator/pedestrian_hold_s'] = pedestrian_hold
    params['/dynamic_rviz_simulator/initial_arm'] = [
        v*3.141592653589793/180. for v in params['/remani_planner_node/fsm/init_state'][2:]]
    planner = {k:v for k,v in params.items() if k.startswith('/remani_planner_node/')}
    params.update({'/model_vis/'+k[len('/remani_planner_node/'):]:v for k,v in planner.items()})
    assert params['/use_sim_time'] is True and params['/whole_body_mppi/simulation'] is False
    assert all(planner['/remani_planner_node/dynamic_point_flow/'+k] == predict
               for k in ('enable','active_mode','active_replan','planning_overlay_enable'))
    rate, horizon = (params['/whole_body_mppi/'+k] for k in ('rate_hz','horizon'))
    assert rate == config.params['/whole_body_mppi/rate_hz'].value
    assert horizon == config.params['/whole_body_mppi/horizon'].value
    (out/'parameters.yaml').write_text(yaml.safe_dump(params))
    (out/'planner_params.yaml').write_text(yaml.safe_dump(planner))
    launch = ET.parse(out/'trial.launch')
    root = launch.getroot()
    for node in root.findall('node'):
        if predict and node.get('name') == 'remani_planner_node':
            # Leave the original RViz topic free for the per-obstacle centre line.
            nominal = '/remani_planner_node/grid_map/dynamic_prediction_nominal'
            vehicle_planner = next(n for n in config.nodes if n.name == 'remani_planner_node')
            ET.SubElement(node, 'remap', {'from':nominal, 'to':dict(vehicle_planner.remap_args)[nominal]})
        if node.get('name') in EXECUTABLES:
            command = ['/usr/bin/python3','-B',str(Path(__file__).resolve()),'--exec-node',
                       mode,node.get('name'),str(out)]
            node.set('launch-prefix',' '.join(shlex.quote(w) for w in command))
        if node.get('name') == 'whole_body_mppi':
            existing = {r.get('from'):r.get('to') for r in node.findall('remap')}
            for name, dest in VEHICLE_REMAPS.items():
                if name not in existing:
                    ET.SubElement(node, 'remap', {'from':name, 'to':dest})
                elif existing[name] != dest:
                    raise ValueError('vehicle simulation has a non-isolated mapping for '+name)
        if node.get('name') == 'dynamic_obstacle_tracker' and not predict:
            root.remove(node)
        if node.get('name') == 'dynamic_rviz_simulator':
            # roslaunch appends the original executable and remappings. The isolated
            # plant starts our timeline and preserves the ROS remap arguments.
            node.set('launch-prefix','/usr/bin/python3 -B '+shlex.quote(str(Path(__file__).resolve()))+' --plant')
    launch.write(out/'trial.launch',encoding='unicode')
    artifacts=[source/k for k in EXECUTABLES.values()]
    if predict:
        artifacts.extend(source/name for name in (
            'devel/lib/mm_remani/dynamic_obstacle_tracker_node',
            'devel/lib/libdynamic_obstacle_tracker_core.so',
            'src/mm_remani/scripts/dynamic_track_visualization.py',
            'src/mm_remani/scripts/mppi_prediction_visualizer.py'))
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
    info.update(scene=scene, pedestrian_hold_s=pedestrian_hold if fixture == 'pedestrian' else None, variant=mode, artifact_root=str(source), artifact_sha256=checks,
                experiment_runner_sha256=sha(Path(__file__).resolve()),
                plant_sha256={f.name:sha(f) for f in [SCRIPTS/'dynamic_rviz_simulator.py',
                    SCRIPTS/'dynamic_rviz_scene.py',SCRIPTS/'standby_simulator.py']},
                captured_params=str(CAPTURE), vehicle_prediction_profile=profile, mppi_prediction_horizon_s=horizon/rate,
                rate_hz=rate, horizon_steps=horizon, deadline_s=params['/whole_body_mppi/deadline_s'],
                current_launch_differences_from_capture=changed_from_capture,
                simulation_exceptions=['/sim command/feedback topics, numerical delayed position-servo plant and synthetic MID360 clouds',
                    'unmodified production MPPI, native startup verification at initialized standby; gated delayed numerical arm feedback, simulated acknowledged command lease'],
                obstacle_information=('real-vehicle tracker and prediction settings on synthetic MID360 scans'
                                      if predict else 'synthetic measured cloud only; no dynamic tracker, truth input or ground-truth forecast'))
    (out/'experiment.json').write_text(json.dumps(info,indent=2)+'\n')
    return out


def first_goal_connections(master, now, last_progress):
    """Query the native publishing process for actual connected TCPROS readers."""
    import xmlrpc.client
    if last_progress is None:
        return None
    stamp, reference = last_progress
    if reference != 0. or not -.01 <= now-stamp <= .15:
        return None
    caller = '/dynamic_rviz_session'
    try:
        code, _, uri = master.lookupNode(caller, '/remani_planner_node')
        if code != 1:
            return None
        code, _, buses = xmlrpc.client.ServerProxy(uri).getBusInfo(caller)
    except (OSError, xmlrpc.client.Error):
        return None
    if code != 1:
        return None
    readers = {b[1] for b in buses if len(b)>=6 and b[2]=='o' and b[3]=='TCPROS'
               and b[4]=='/planning/trajectory' and b[5]}
    if not {'/mm_controller_node','/whole_body_mppi'} <= readers:
        return None
    return dict(progress_source_s=stamp, checked_sim_s=now, reference=reference,
                trajectory_tcp_readers=sorted(readers))


def main():
    import run_dynamic_rviz_sim as view
    # Reuse the complete session recorder, graph limits, RViz relay and teardown.
    # Its readiness rule assumes prediction is enabled. The vehicle legitimately
    # reports dynamic_valid=0 when dynamic_enabled=0 (snapshot fields 19, 28).
    session = inspect.getsource(view.main)
    before = 'h[4]==1 and h[19]==1 and'
    if session.count(before) != 1:
        raise RuntimeError('session readiness rule changed; review vehicle parity')
    session = session.replace(before, 'h[4]==1 and h[28]==int(prediction_enabled) and h[19]==int(prediction_enabled) and')
    # Collect the closed-loop speed-limit signal and actual commanded reference
    # progress. These observations do not publish to the graph.
    anchor = "        start_pub = rospy.Publisher("
    if session.count(anchor) != 1:
        raise RuntimeError('session recorder changed; review subscriptions')
    session = session.replace(anchor, """        from geometry_msgs.msg import Vector3Stamped
        def progress(msg):
            if msg.header.frame_id == 'trajectory_progress':
                last['controller_progress_source'] = (msg.header.stamp.to_sec(), msg.vector.x)
            if rospy.get_time() - last.get('progress_recorded',0) >= .1:
                record('controller_progress',[msg.vector.x,msg.vector.y,msg.vector.z])
                last['progress_recorded']=rospy.get_time()
        subscribers.extend([
            rospy.Subscriber('/planning/safety_speed_limit',Float64,lambda msg: record('safety_speed_limit',msg.data),queue_size=20),
            rospy.Subscriber('/mm_controller_node/trajectory_progress',Vector3Stamped,progress,queue_size=20)])
""" + anchor)
    session = session.replace("            state = value.get('state')",
        "            record('mppi_full',value)\n            state = value.get('state')")
    source = "        start_pub = rospy.Publisher("
    session = session.replace(source, """        from control_msgs.msg import JointTrajectoryControllerState
        from piper_msgs.msg import PiperExecutionState
        def hint(m):
            record('base_obstruction',dict(stamp_ns=m.header.stamp.to_nsec(),frame=m.header.frame_id,
                x=m.point.x,y=m.point.y,signed_reference=m.point.z))
        def arm_reference(m):
            record('native_joint_target',dict(stamp_ns=m.header.stamp.to_nsec(),q=list(m.desired.positions)))
        def gate_state(m):
            flag = (m.enabled,m.feedback_valid,m.command_active,m.stop_latched)
            if flag != last.get('piper_gate'):
                record('numerical_arm_gate',dict(stamp_ns=m.header.stamp.to_nsec(),until_ns=m.valid_until.to_nsec(),
                    enabled=m.enabled,feedback_valid=m.feedback_valid,command_active=m.command_active,
                    stop_latched=m.stop_latched))
                last['piper_gate'] = flag
        subscribers.extend([
            rospy.Subscriber('/planning/mppi_base_obstruction',PointStamped,hint,queue_size=100),
            rospy.Subscriber('/planning/mppi_refresh_request',Float64MultiArray,lambda m:record('mppi_refresh',list(m.data)),queue_size=100),
            rospy.Subscriber('/sim/piper_execution_state',PiperExecutionState,gate_state,queue_size=30),
            rospy.Subscriber('/mm_controller_node/joint_cmd',JointTrajectoryControllerState,arm_reference,queue_size=100),
            rospy.Subscriber('/tracking_fault',Bool,lambda m:record('tracking_fault',m.data),queue_size=100),
            rospy.Subscriber('/planning/finish',Bool,lambda m:record('planner_finish',m.data),queue_size=30)])
""" + source)
    # Reuse the existing snapshot subscription to avoid a second large-field transport.
    session = session.replace("                last['snapshot'] = list(message.data[:32])",
                              "                last['snapshot'] = list(message.data[:32])\n                if last.get('field_header')!=message.data[14]:\n                    record('collision_snapshot_header',last['snapshot'])\n                    last['field_header']=message.data[14]")
    # A controller's goal-independent progress packet follows fresh odom/joints,
    # AUTO_STAY -> CMD_CTRL and the first successful process() tick. Registration
    # alone cannot deliver a first non-latched polynomial over an unopened link.
    anchor = "            if frozen and ready and receivers_ready and 'reference_connections' not in result:"
    if session.count(anchor)!=1:
        raise RuntimeError('goal dispatch readiness rule changed')
    session = session.replace(anchor, """            if 'goal_sent' not in result:
                first_goal_ready = (first_goal_connections(server, now, last.get('controller_progress_source'))
                                    if ready and receivers_ready else None)
                receivers_ready = bool(first_goal_ready)
""" + anchor)
    anchor = "                    goal_pub.publish(goal)"
    if session.count(anchor)!=1:
        raise RuntimeError('goal publication point changed')
    session = session.replace(anchor, """                    if 'goal_sent' not in result:
                        result['initial_reference_readiness'] = first_goal_ready
                        record('initial_reference_readiness',first_goal_ready)
""" + anchor)
    fixture_args = argparse.ArgumentParser(add_help=False)
    fixture_args.add_argument('--baseline', action='store_true')
    fixture_args.add_argument('--predict', action='store_true',
                              help='use the current real-vehicle pedestrian prediction profile')
    fixture_args.add_argument('--fixture', choices=('pedestrian','crossing','head_on','empty'), default='pedestrian')
    fixture_args.add_argument('--pedestrian-hold', type=float, default=4.)
    flags, remaining = fixture_args.parse_known_args()
    if flags.baseline and flags.predict:
        fixture_args.error('the baseline predates the real pedestrian prediction profile')
    if not math.isfinite(flags.pedestrian_hold) or not 0. <= flags.pedestrian_hold <= 120.:
        fixture_args.error('--pedestrian-hold must be finite and in [0, 120] s')
    if flags.fixture != 'pedestrian' and flags.pedestrian_hold != 4.:
        fixture_args.error('--pedestrian-hold requires the pedestrian fixture')
    sys.argv[1:] = remaining
    env = dict(vars(view), first_goal_connections=first_goal_connections, prediction_enabled=flags.predict,
               prepare_view=lambda args: prepare(args,view,flags.baseline,flags.fixture,flags.pedestrian_hold,flags.predict))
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

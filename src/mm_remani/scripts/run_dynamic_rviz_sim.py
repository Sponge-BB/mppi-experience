#!/usr/bin/python3
"""Current REMANI/MPPI in live RViz, isolated from all hardware command topics."""
import argparse
from collections import Counter, deque
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from run_standby_sim import ROOT, prepare
import psutil
import rospy
from rospy.numpy_msg import numpy_msg
import yaml
from geometry_msgs.msg import PointStamped, PoseStamped
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import Bool, Float64, Float64MultiArray, String
from visualization_msgs.msg import MarkerArray
from quadrotor_msgs.msg import PolynomialTraj
from rosgraph_msgs.msg import Log


EXEC_REFERENCE = '/planning/trajectory'
RAW_REFERENCE = '/sim/native_reference'
RAW_FINISH = '/sim/native_finish'
RAW_SPEED_LIMIT = '/sim/native_speed_limit'


def copy_console_output(pipe, log):
    with pipe:
        for line in pipe:
            log.write(line)
            print(line, end='', flush=True)


class InitialReferenceGate:
    """Select a single whole native plan, keeping its consecutive gear blocks."""
    def __init__(self):
        self.stamp = None
        self.forwarding = False

    def select(self, message):
        if message.action != PolynomialTraj.ACTION_ADD:
            # The frozen comparison has no slow-layer control authority after
            # initial delivery. Independent MPPI checks and plant contact
            # detection remain active on the isolated numerical graph.
            return False, 'native_control_action_suppressed'
        stamp = message.header.stamp.to_nsec()
        if message.trajectory_id == 1:
            self.forwarding = self.stamp is None
            if self.forwarding:
                self.stamp = stamp
        if self.forwarding and stamp == self.stamp:
            return True, 'initial_reference_block'
        return False, 'replacement_reference_block'


def prepare_view(args):
    trial = SimpleNamespace(out=args.out, group=args.group, seed=11, scene='empty',
        goal_x=None, duration=args.duration, realtime_factor=1., uncertainty_scale=1.,
        arm_execution_model='position_servo', sensor_model=args.sensor_model, native_standby=True)
    out = prepare(trial)
    params = yaml.safe_load((out/'parameters.yaml').read_text())
    planner = '/remani_planner_node/'
    params.update({planner+k: v for k, v in {
        'grid_map/map_size_x':10., 'grid_map/map_size_y':8.,
        'grid_map/local_update_range_x':3.5, 'grid_map/local_update_range_y':3.5,
        'grid_map/use_load_map':True, 'grid_map/live_only_startup':False,
        'fsm/manual_use_work_arm_waypoint':False,
        'fsm/manual_target_end_arm_standby':False,
        'fsm/manual_restore_standby_after_goal':False,
        'mppi/enable':args.group != 'native'}.items()})
    # The simulation publishes known arena walls on this latched cloud, even
    # when the real-robot launch is temporarily configured without its PCD.
    params['/dynamic_obstacle_tracker/static_map_topic'] = '/sim/static_cloud'
    params['/dynamic_obstacle_tracker/require_static_map'] = True
    old = '/standby_simulator/'
    for key in list(params):
        if key.startswith(old):
            params['/dynamic_rviz_simulator/'+key[len(old):]] = params.pop(key)
    params.update({'/dynamic_rviz_simulator/'+k:v for k,v in {
        'interactive':True, 'record_enabled':True, 'scene':args.scene,
        'group':args.group, 'wait_for_viewer':not args.auto_start, 'arena_half_extents':[4.,3.]}.items()})
    params['/mppi_prediction_visualizer/delivered_only'] = True
    params['/mppi_prediction_visualizer/active_topic'] = '/sim/active'
    params['/whole_body_mppi/native_arm_startup'] = False
    # Both RViz scenes use a 1 s MPPI horizon at the existing 10 Hz rate.
    params['/whole_body_mppi/horizon'] = 10
    params.update({'/model_vis/'+k[len(planner):]:v
                   for k,v in list(params.items()) if k.startswith(planner)})
    params['/model_vis/publish_tf'] = False
    # RViz loads the collision mesh even when only the visual mesh is displayed.
    params['/robot_description'] = params['/robot_description'].replace(
        'meshes/arm/dae/base_link.stl', 'meshes/arm/base_link.stl')
    params['/sim_robot_state_publisher/publish_frequency'] = 30.
    (out/'parameters.yaml').write_text(yaml.safe_dump(params))
    (out/'planner_params.yaml').write_text(yaml.safe_dump(
        {k:v for k,v in params.items() if k.startswith(planner)}))
    launch = ET.parse(out/'trial.launch')
    root = launch.getroot()
    for node in root.findall('node'):
        freeze_planner = args.group == 'mppi_frozen' and node.get('name') == 'remani_planner_node'
        for remap in node.findall('remap'):
            if remap.get('to') == '/velodyne_points_mapping':
                remap.set('to','/sim/cloud')
            if freeze_planner and remap.get('from') in ('~planning/trajectory','~planning/finish'):
                remap.set('to', RAW_REFERENCE if remap.get('from') == '~planning/trajectory' else RAW_FINISH)
        if freeze_planner:
            ET.SubElement(node,'remap',{'from':'/planning/safety_speed_limit','to':RAW_SPEED_LIMIT})
        if node.get('name') == 'standby_simulator':
            node.set('name', 'dynamic_rviz_simulator')
            node.set('type', 'dynamic_rviz_simulator.py')
        if node.get('name') == 'real_base_tracker':
            ET.SubElement(node, 'remap', {'from':'/mm/joint_states','to':'/sim/joint_states'})
    model = ET.SubElement(root, 'node', pkg='fake_mm', type='model_vis', name='model_vis', output='log')
    for source,target in {'~odometry':'/sim/odom','~joint_state':'/sim/joint_states',
        '~gripper_state':'/sim/gripper_state','~vis_mm':'/sim/model_mesh_raw'}.items():
        ET.SubElement(model, 'remap', {'from':source,'to':target})
    if args.group != 'native':
        ET.SubElement(root, 'node', pkg='mm_remani', type='mppi_prediction_visualizer.py',
            name='mppi_prediction_visualizer', output='log')
    description = ET.SubElement(root,'node',pkg='robot_state_publisher',
        type='robot_state_publisher',name='sim_robot_state_publisher',output='log')
    ET.SubElement(description,'remap',{'from':'joint_states','to':'/sim/urdf_joint_states'})
    # roslaunch advertises its master using ROS_IP. Keep each local algorithm's
    # master URI on loopback so its existing simulation interlock still applies.
    for node in root.findall('node'):
        ET.SubElement(node, 'env', name='ROS_MASTER_URI', value='http://127.0.0.1:11466')
        if node.get('name') in ('remani_planner_node','whole_body_mppi','dynamic_rviz_simulator'):
            ET.SubElement(node,'remap',{'from':'/move_base_simple/goal','to':'/sim/navigation_goal'})
    launch.write(out/'trial.launch', encoding='unicode')
    (out/'experiment.json').write_text(json.dumps(dict(
        group=args.group, scene=args.scene, sensor_model=args.sensor_model,
        source='current project; native means MPPI disabled, not untouched upstream',
        reference_policy=('first complete native plan for one goal; later ADDs suppressed; '
                          'native cancellation, warnings, finish and speed limits are diagnostic only; '
                          'slow planner still runs; MPPI collision, braking, input age and plant contact '
                          'checks remain active on the isolated numerical graph'
                          if args.group == 'mppi_frozen' else 'all native plans'),
        hardware_connected=False, numeric_plant=True, realtime_factor=1.,
        command_topics=['/sim/cmd_vel','/sim/joint_ctrl_single'],
        master=os.environ['ROS_MASTER_URI'], advertised_ip=args.host_ip,
        arena_half_extents_m=[4.,3.], duration_s=args.duration,
        measurement_delay_s=.02, goal_x=args.goal_x, auto_start=args.auto_start,
        initial_arm_rad=params['/dynamic_rviz_simulator/initial_arm'],
        mppi_prediction_horizon_s=(params['/whole_body_mppi/horizon'] /
                                   params['/whole_body_mppi/rate_hz']),
        limitations='bounded numerical position-servo plant; no hardware timing certification; '
                    'ideal sensor shows complete sampled surfaces, mid360 adds geometric FOV and box occlusion'), indent=2)+'\n')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=['native','mppi_arm','mppi_frozen'], default='mppi_arm')
    parser.add_argument('--scene', choices=['empty','arm_box','head_on','arm_head_on','multi_crossing'], default='arm_box')
    parser.add_argument('--sensor-model', choices=['ideal','mid360'], default='ideal')
    parser.add_argument('--duration', type=float, default=0., help='0 until Ctrl+C; otherwise 5..120 simulated seconds')
    parser.add_argument('--goal-x', type=float, default=3., help='preset forward goal in meters for RViz Publish Point or --auto-start')
    parser.add_argument('--auto-start', action='store_true', help='run the preset goal as soon as ready (unattended batch)')
    parser.add_argument('--host-ip', default='192.168.137.128', help='l LAN IP advertised to hai RViz')
    parser.add_argument('--out', type=Path, default=ROOT/'experiments/rviz_dynamic_sim/results'/time.strftime('%Y%m%d-%H%M%S'))
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--foreground', action='store_true',
                        help='use the simulation master started by the foreground launch and show node logs')
    args = parser.parse_args()
    if not math.isfinite(args.duration) or not (args.duration == 0. or 5. <= args.duration <= 120.):
        parser.error('--duration must be 0 or 5..120')
    if args.goal_x is not None and (not math.isfinite(args.goal_x) or not .2 <= args.goal_x <= 3.2):
        parser.error('--goal-x must be 0.2..3.2 m inside arena')
    try:
        socket.inet_aton(args.host_ip)
    except OSError:
        parser.error('--host-ip must be an IPv4 address')
    # The master remains local for production MPPI's existing simulation guard;
    # only the advertised TCPROS/XMLRPC addresses use the LAN interface.
    os.environ['ROS_IP'] = args.host_ip
    os.environ.pop('ROS_HOSTNAME', None)
    if not args.prepare_only:
        # Keep this descriptor until the session ends. Both the standalone runner
        # and the roslaunch entry can be started from more than one terminal.
        trial_lock = open(__file__, 'rb')
        try:
            fcntl.flock(trial_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('已有一轮仿真在运行，请在原启动终端按 Ctrl+C。')
        with socket.socket() as probe:
            probe.settimeout(.5)
            occupied = probe.connect_ex(('127.0.0.1',11466)) == 0
            if occupied and not args.foreground:
                parser.error('port 11466 occupied; close the other simulation first')
        if args.foreground:
            if not occupied:
                parser.error('foreground launch requires its simulation master on port 11466')
            import rosgraph
            pubs, subs, _ = rosgraph.Master('/pedestrian_sim_preflight').getSystemState()
            if (any(name == '/clock' for name, _ in pubs) or
                    any(name in ('/cmd_vel', '/joint_ctrl_single', '/enable_flag') for name, _ in pubs+subs)):
                parser.error('port 11466 already serves another simulation or hardware controller')
    out = prepare_view(args)
    print('Simulation files:',out,flush=True)
    if args.prepare_only:
        return
    os.environ['ROS_LOG_DIR'] = str(out/'roslog')
    log = (out/'launch.log').open('w', buffering=1)
    # roslaunch logs its environment; simulation needs no service credentials.
    child_env = {k:v for k,v in os.environ.items()
                 if not any(word in k.upper() for word in ('TOKEN','PASSWORD','SECRET','API_KEY','AUTH_KEY'))}
    launch_cmd = ['roslaunch', '--port', '11466']
    if args.foreground:
        # The tee uses a pipe. Keep native planner/controller output live as well.
        launch_cmd = ['stdbuf', '-oL', '-eL'] + launch_cmd + ['--wait', '--screen', '--no-summary']
        child_env['PYTHONUNBUFFERED'] = '1'
    proc = subprocess.Popen(launch_cmd+[str(out/'trial.launch')],
        stdout=subprocess.PIPE if args.foreground else log, stderr=subprocess.STDOUT,
        env=child_env, start_new_session=True, text=True, errors='replace')
    console = None
    if args.foreground:
        console = threading.Thread(target=copy_console_output, args=(proc.stdout, log), daemon=True)
        console.start()
    began = time.monotonic()
    result = dict(reason='starting', hardware_connected=False, peak_graph_rss_mib=0.)
    last, delivered, counts = {},deque(maxlen=40),Counter()
    subscribers, streams = [],[]
    lock = threading.Lock()
    try:
        import xmlrpc.client
        for _ in range(250):
            if proc.poll() is not None:
                raise RuntimeError('roslaunch exited; see '+str(out/'launch.log'))
            try:
                server = xmlrpc.client.ServerProxy(os.environ['ROS_MASTER_URI'])
                if server.getParam('/dynamic_rviz_session','/use_sim_time')[2] is True:
                    break
            except OSError:
                pass
            time.sleep(.1)
        else:
            raise RuntimeError('isolated master startup timeout')
        rospy.init_node('dynamic_rviz_session',disable_signals=True)
        evidence = (out/'control_events.jsonl').open('w', buffering=1)
        streams.append(evidence)
        def record(kind,data):
            with lock:
                evidence.write(json.dumps(dict(ros_time=rospy.get_time(),kind=kind,data=data),default=str)+'\n')
        def status(message):
            try:
                value = json.loads(message.data)
            except ValueError:
                return
            state = value.get('state')
            counts['mppi:'+str(state)] += 1
            if state == 'command_delivered':
                delivered.append(rospy.get_time())
            if state != last.get('status') or time.monotonic()-last.get('recorded',0) > .2:
                small = {k:v for k,v in value.items() if k in (
                    'state','reason','mode','feasible','candidates','min_gap','external_min_gap',
                    'reference_source','reference_status','reference_revision','selected_family',
                    'selection','cycle_ms','snapshot','control','command','native_gear',
                    'hold_reason','base_obstruction_search','arm_motion')}
                record('mppi_status',small)
                last['recorded'] = time.monotonic()
            last['status'] = state
        def snapshot(message):
            if len(message.data) >= 32:
                last['snapshot'] = list(message.data[:32])
        def scene(message):
            value = json.loads(message.data)
            if value.get('phase') != last.get('phase'):
                record('scene',value)
            last['phase'],last['scene'] = value.get('phase'),value
        def reference_block(message):
            return dict(action=message.action, id=message.trajectory_id, stamp_ns=message.header.stamp.to_nsec(),
                        gear=message.singul, pieces=len(message.trajectory),
                        duration_s=sum(piece.duration for piece in message.trajectory))
        frozen = args.group == 'mppi_frozen'
        if frozen:
            gate = InitialReferenceGate()
            reference_pub = rospy.Publisher(EXEC_REFERENCE,PolynomialTraj,queue_size=100)
            def raw_planner_control(kind,message):
                counts[kind] += 1
                if kind not in last or last[kind] != message.data:
                    record(kind, message.data)
                    last[kind] = message.data
            subscribers.extend([
                rospy.Subscriber(RAW_FINISH,Bool,lambda msg: raw_planner_control('native_finish',msg),queue_size=20),
                rospy.Subscriber(RAW_SPEED_LIMIT,Float64,
                    lambda msg: raw_planner_control('native_speed_limit',msg),queue_size=20)])
        def trajectory(message):
            counts['native_trajectories'] += 1
            record('native_trajectory',str(message))
            counts['native_action:'+str(message.action)] += 1
            if frozen:
                forward, policy = gate.select(message)
                if forward:
                    reference_pub.publish(message)
                counts['freeze:'+policy] += 1
                record('reference_gate',dict(reference_block(message), forwarded=forward, policy=policy))
        def executed_reference(message):
            counts['execution_action:'+str(message.action)] += 1
            record('execution_reference',reference_block(message))
        def occupied(message):
            if message.width*message.height:
                last['occupied_at'] = rospy.get_time()
        def dynamic_points(message):
            points = message.width * message.height
            present = bool(points)
            counts['dynamic_frames_nonempty' if present else 'dynamic_frames_empty'] += 1
            now = rospy.get_time()
            if present != last.get('dynamic_present') or now-last.get('dynamic_recorded',0.) >= .5:
                record('dynamic_points',dict(points=points,stamp=message.header.stamp.to_sec()))
                last.update(dynamic_present=present,dynamic_recorded=now)
        def planner_log(message):
            if message.name == '/remani_planner_node' and 'Static global map full ESDF is ready' in message.msg:
                last['static_ready'] = True
        def predicted(message):
            counts['prediction_messages'] += 1
        mesh_pub = rospy.Publisher('/model_vis/vis_mm',MarkerArray,queue_size=1)
        urdf_joints = rospy.Publisher('/sim/urdf_joint_states',JointState,queue_size=1)
        def render_joints(message):
            # Arm feedback is unchanged. Wheels are visual stationary joints;
            # gripper remains at its neutral open position for these trials.
            render = JointState(header=message.header)
            render.name = list(message.name)+['fr_wheel_joint','fl_wheel_joint',
                'br_wheel_joint','bl_wheel_joint','joint7','joint8']
            render.position = list(message.position)+[0.]*6
            urdf_joints.publish(render)
        def meshes(message):
            for marker in message.markers:
                for package in ('mm_config','piper_description'):
                    token = '/'+package+'/'
                    if marker.mesh_resource.startswith('file://') and token in marker.mesh_resource:
                        marker.mesh_resource = 'package://'+package+'/'+marker.mesh_resource.split(token,1)[1]
                        break
            mesh_pub.publish(message)
            counts['mesh_messages'] += 1
        subscribers.extend([
            rospy.Subscriber('/sim/scene_status',String,scene,queue_size=1),
            rospy.Subscriber(RAW_REFERENCE if frozen else EXEC_REFERENCE,PolynomialTraj,trajectory,queue_size=100),
            rospy.Subscriber('/rosout_agg',Log,planner_log,queue_size=100),
            rospy.Subscriber('/dynamic_points',PointCloud2,dynamic_points,queue_size=1),
            rospy.Subscriber('/remani_planner_node/grid_map/occupancy_inflate',PointCloud2,occupied,queue_size=1),
            rospy.Subscriber('/sim/model_mesh_raw',MarkerArray,meshes,queue_size=1)])
        subscribers.append(rospy.Subscriber(EXEC_REFERENCE,PolynomialTraj,executed_reference,queue_size=100))
        subscribers.append(rospy.Subscriber('/sim/joint_states',JointState,render_joints,queue_size=1))
        if args.group != 'native':
            subscribers.extend([
                rospy.Subscriber('/mppi/status',String,status,queue_size=10),
                rospy.Subscriber('/mppi/collision_snapshot',numpy_msg(Float64MultiArray),snapshot,
                    queue_size=1,buff_size=8*1024**2),
                rospy.Subscriber('/mppi/prediction_rollouts',numpy_msg(Float64MultiArray),predicted,queue_size=1)])
        start_pub = rospy.Publisher('/sim/start',Bool,queue_size=1,latch=True)
        goal_pub = rospy.Publisher('/sim/navigation_goal',PoseStamped,queue_size=1)
        viewer_goals = deque(maxlen=1)
        play = threading.Event()
        if args.auto_start:
            play.set()
        subscribers.extend([
            rospy.Subscriber('/sim/play',PointStamped,lambda _: play.set(),queue_size=1),
            rospy.Subscriber('/move_base_simple/goal',PoseStamped,viewer_goals.append,queue_size=1)])
        announced = False
        started,last_print = None,0.
        while proc.poll() is None and not rospy.is_shutdown():
            try:
                processes = [psutil.Process(proc.pid)]+psutil.Process(proc.pid).children(recursive=True)
            except psutil.Error:
                break
            rss = 0
            for process in processes:
                try:
                    rss += process.memory_info().rss
                except psutil.Error:
                    pass
            result['peak_graph_rss_mib'] = max(result['peak_graph_rss_mib'],rss/1024**2)
            if psutil.virtual_memory().available < 1200*1024**2 or rss > 1600*1024**2:
                result['reason'] = 'memory_guard'
                break
            if (out/'result.json').exists():
                result['reason'] = 'plant_finished'
                break
            now = rospy.get_time()
            h = last.get('snapshot',[])
            if args.group == 'native':
                ready = (last.get('static_ready',False) and
                    now-last.get('occupied_at',-1e6) < 1. and bool(last.get('scene')))
            else:
                ready = len(h)==32 and h[4]==1 and h[19]==1 and sum(now-t<1.5 for t in list(delivered)) >= 5
            receivers_ready = goal_pub.get_num_connections() >= (2 if args.group == 'native' else 3)
            if frozen and ready and receivers_ready and 'reference_connections' not in result:
                pubs, subs, _ = server.getSystemState(rospy.get_name())[2]
                publishers, subscribers_by_topic = dict(pubs), dict(subs)
                inputs = subscribers_by_topic.get(EXEC_REFERENCE, [])
                raw_topics = (RAW_REFERENCE,RAW_FINISH,RAW_SPEED_LIMIT)
                if (all(publishers.get(t) == ['/remani_planner_node']
                        and rospy.get_name() in subscribers_by_topic.get(t, [])
                        and not {'/mm_controller_node','/whole_body_mppi'}.intersection(subscribers_by_topic[t])
                        for t in raw_topics)
                        and not publishers.get('/planning/finish') and not publishers.get('/planning/safety_speed_limit')
                        and publishers.get(EXEC_REFERENCE) == [rospy.get_name()]
                        and {'/mm_controller_node','/whole_body_mppi'} <= set(inputs)
                        and reference_pub.get_num_connections() >= 3):
                    result['reference_connections'] = dict(native_source=publishers[RAW_REFERENCE],
                        execution_source=publishers[EXEC_REFERENCE], execution_readers=inputs,
                        raw_readers={t:subscribers_by_topic[t] for t in raw_topics},
                        execution_finish_publishers=[], execution_speed_limit_publishers=[])
                else:
                    receivers_ready = False
            if ready and receivers_ready and start_pub.get_num_connections() and not announced:
                announced = True
                print('READY: RViz 用 Publish Point 点击机器人开始预设路线，或用 2D Nav Goal 指定目标。',flush=True)
            if announced and ready and receivers_ready and started is None and (play.is_set() or viewer_goals):
                started = now
                start_pub.publish(Bool(True))
            if not announced and time.monotonic()-began > 100.:
                result['reason'] = 'readiness_timeout'
                break
            if started is not None and last.get('scene',{}).get('start_time_s') is not None and receivers_ready:
                goal = None
                if viewer_goals:
                    goal = viewer_goals.popleft()
                    source = 'rviz_goal'
                    if frozen and 'goal_sent' in result:
                        print('冻结参考组每次只运行一个目标；请重新启动以测试另一目标。',flush=True)
                        goal = None
                elif play.is_set() and 'goal_sent' not in result:
                    goal = PoseStamped()
                    goal.header.frame_id,goal.header.stamp = 'world',rospy.Time.now()
                    goal.pose.position.x,goal.pose.orientation.w = args.goal_x,1.
                    source = 'auto_goal' if args.auto_start else 'viewer_start'
                if goal is not None:
                    goal_pub.publish(goal)
                    result['goal_sent'] = goal.pose.position.x
                    record(source,goal.pose.position.x)
            if time.monotonic()-last_print > 15.:
                print('phase=',last.get('phase'),'MPPI=',last.get('status'),
                    'graph_MiB=',round(rss/1024**2),'sim_s=',round(now,2),flush=True)
                last_print = time.monotonic()
            time.sleep(.1)
        else:
            result['reason'] = 'roslaunch_exited'
        result.update(last_status=last.get('status'),start_ros_time=started,last_scene=last.get('scene'))
    except KeyboardInterrupt:
        result['reason'] = 'user_interrupt'
    except Exception as exc:
        result.update(reason='error',error=str(exc))
        raise
    finally:
        for subscriber in subscribers:
            subscriber.unregister()
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGINT)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                proc.wait(timeout=5)
        for stream in streams:
            stream.close()
        if console is not None:
            console.join()
        log.close()
        result.update(wall_s=time.monotonic()-began,counts=dict(counts))
        (out/'session.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()

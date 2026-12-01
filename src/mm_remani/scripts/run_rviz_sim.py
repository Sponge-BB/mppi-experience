#!/usr/bin/python3
"""Interactive REMANI/MPPI simulation on its own localhost ROS master."""
import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

# Reuse the audited simulation graph and its forced localhost environment.
from run_standby_sim import ROOT, prepare
import psutil
import rospy
import yaml
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool, Float64MultiArray, String
from visualization_msgs.msg import Marker
from standby_simulator import actor_at


def prepare_view(args):
    trial = SimpleNamespace(out=args.out, group=args.group, seed=11, scene='empty',
        goal_x=None, duration=120., realtime_factor=1., uncertainty_scale=1.,
        arm_execution_model='position_servo', sensor_model='mid360')
    out = prepare(trial)
    params = yaml.safe_load((out/'parameters.yaml').read_text())
    planner = '/remani_planner_node/'
    params.update({planner+k: v for k, v in {
        'grid_map/map_size_x': 8., 'grid_map/map_size_y': 8.,
        'grid_map/local_update_range_x': 3.5, 'grid_map/local_update_range_y': 3.5,
        'fsm/manual_use_work_arm_waypoint': False,
        'fsm/manual_target_end_arm_standby': False,
        'fsm/manual_restore_standby_after_goal': False}.items()})
    params.update({'/standby_simulator/'+k: v for k, v in {
        'interactive': True, 'duration': args.duration, 'record_enabled': False,
        'arena_half_extents': [3., 3.],
        'scene': 'rviz_crossing' if args.scene == 'crossing' else 'empty'}.items()})
    params['/whole_body_mppi/native_arm_startup'] = False
    # Current model/geometry parameters, only used to render measured states.
    params.update({'/model_vis/'+k[len(planner):]: v
                   for k, v in list(params.items()) if k.startswith(planner)})
    params['/model_vis/publish_tf'] = False  # Plant owns world/odom/base TF.
    (out/'parameters.yaml').write_text(yaml.safe_dump(params))
    launch = ET.parse(out/'trial.launch')
    root = launch.getroot()
    model = ET.SubElement(root, 'node', pkg='fake_mm', type='model_vis',
                          name='model_vis', output='log')
    for source, target in {'~odometry': '/sim/odom', '~joint_state': '/sim/joint_states',
                           '~gripper_state': '/sim/gripper_state'}.items():
        ET.SubElement(model, 'remap', {'from': source, 'to': target})
    if args.group != 'native':
        ET.SubElement(root, 'node', pkg='mm_remani', type='mppi_prediction_visualizer.py',
                      name='mppi_prediction_visualizer', output='log')
    if not args.no_rviz:
        ET.SubElement(root, 'node', pkg='rviz', type='rviz', name='rviz',
            args='-d '+str(ROOT/'src/mm_remani/rviz/interactive_sim.rviz'), required='true')
    launch.write(out/'trial.launch', encoding='unicode')
    (out/'experiment.json').write_text(json.dumps(dict(
        mode='interactive_rviz', group=args.group, scene=args.scene,
        master=os.environ['ROS_MASTER_URI'], hardware_connected=False,
        command_topics=['/sim/cmd_vel', '/sim/joint_ctrl_single'],
        arena_half_extents_m=[3., 3.], duration_s=args.duration,
        numeric_plant=True, hardware_timing_reproduced=False,
        no_animation_export=True), indent=2)+'\n')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=['native', 'mppi_arm'], default='mppi_arm',
                        help='native uses current REMANI with MPPI disabled')
    parser.add_argument('--scene', choices=['empty', 'crossing'], default='empty')
    parser.add_argument('--out', type=Path,
        default=ROOT/'experiments/online_remani_validation/results'/time.strftime('rviz_%Y%m%d-%H%M%S'))
    parser.add_argument('--duration', type=float, default=0.,
                        help='0 runs until RViz closes or Ctrl+C; otherwise 1..120 simulated seconds')
    parser.add_argument('--goal-x', type=float, help='optional initial goal; otherwise use RViz 2D Nav Goal')
    parser.add_argument('--no-rviz', action='store_true', help='headless verification only')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if not math.isfinite(args.duration) or not (args.duration == 0. or 1. <= args.duration <= 120.):
        parser.error('--duration must be 0 or 1..120 seconds')
    if args.goal_x is not None and (not math.isfinite(args.goal_x) or not .1 <= args.goal_x <= 2.4):
        parser.error('--goal-x must be 0.1..2.4 m, inside the simulation arena')
    if not args.prepare_only:
        with socket.socket() as probe:
            probe.settimeout(.5)
            if probe.connect_ex(('127.0.0.1', 11466)) == 0:
                parser.error('simulation port 11466 is occupied; close the existing simulation first')
        if not args.no_rviz and not os.environ.get('DISPLAY'):
            parser.error('DISPLAY is unset; run this command in a desktop terminal')
    out = prepare_view(args)
    print('Simulation files:', out, flush=True)
    if args.prepare_only:
        return
    os.environ['ROS_LOG_DIR'] = str(out/'roslog')
    log = (out/'launch.log').open('w')
    proc = subprocess.Popen(['roslaunch', '--port', '11466', str(out/'trial.launch')],
        stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy(), start_new_session=True)
    began = time.monotonic()
    result = dict(reason='starting', hardware_connected=False, peak_graph_rss_mib=0.)
    last, delivered = {}, deque(maxlen=20)
    subscribers = []
    try:
        import xmlrpc.client
        for _ in range(200):
            if proc.poll() is not None:
                raise RuntimeError('roslaunch exited; see '+str(out/'launch.log'))
            try:
                server = xmlrpc.client.ServerProxy(os.environ['ROS_MASTER_URI'])
                if server.getParam('/rviz_sim', '/use_sim_time')[2] is True:
                    break
            except OSError:
                pass
            time.sleep(.1)
        else:
            raise RuntimeError('isolated ROS master startup timed out')
        rospy.init_node('rviz_sim_session', disable_signals=True)
        def on_status(message):
            status = json.loads(message.data)
            last['status'] = status.get('state')
            if last['status'] == 'command_delivered':
                delivered.append(rospy.get_time())
        def on_snapshot(message):
            if len(message.data) >= 32:
                last['snapshot'] = list(message.data[:32])
        def on_finish(message):
            if message.data:
                result['finish_received'] = True
        subscribers.extend([
            rospy.Subscriber('/mppi/status', String, on_status, queue_size=1),
            rospy.Subscriber('/mppi/collision_snapshot', Float64MultiArray, on_snapshot,
                             queue_size=1, buff_size=8*1024**2),
            rospy.Subscriber('/planning/finish', Bool, on_finish, queue_size=1)])
        start_pub = rospy.Publisher('/sim/start', Bool, queue_size=1, latch=True)
        goal_pub = rospy.Publisher('/move_base_simple/goal', PoseStamped, queue_size=1)
        actor_pub = rospy.Publisher('/sim/obstacle_marker', Marker, queue_size=1)
        started = None
        last_print = 0.
        while proc.poll() is None and not rospy.is_shutdown():
            processes = [psutil.Process(proc.pid)]+psutil.Process(proc.pid).children(recursive=True)
            rss = 0
            for process in processes:
                try:
                    rss += process.memory_info().rss
                except psutil.Error:
                    pass
            result['peak_graph_rss_mib'] = max(result['peak_graph_rss_mib'], rss/1024**2)
            if psutil.virtual_memory().available < 1200*1024**2 or rss > 1600*1024**2:
                result['reason'] = 'memory_guard'
                break
            if (out/'result.json').exists():
                result['reason'] = 'plant_finished'
                break
            now = rospy.get_time()
            h = last.get('snapshot', [])
            ready = len(h) == 32 and h[4] == 1 and h[19] == 1
            if args.group != 'native':
                ready = ready and sum(now-t < 1.5 for t in list(delivered)) >= 5
            if ready and started is None and start_pub.get_num_connections() > 0:
                started = now
                start_pub.publish(Bool(True))
                print('READY: use RViz 2D Nav Goal inside the walls. Close RViz or Ctrl+C to exit.', flush=True)
            if started is None and time.monotonic()-began > 100.:
                result['reason'] = 'readiness_timeout'
                break
            if (started is not None and args.goal_x is not None and not result.get('goal_sent')
                    and goal_pub.get_num_connections() >= (1 if args.group == 'native' else 2)):
                goal = PoseStamped()
                goal.header.frame_id = 'world'
                goal.header.stamp = rospy.Time.now()
                goal.pose.position.x = args.goal_x
                goal.pose.orientation.w = 1.
                goal_pub.publish(goal)
                result['goal_sent'] = args.goal_x
            marker = Marker()
            marker.header.frame_id = 'world'
            marker.header.stamp = rospy.Time.now()
            marker.ns = 'simulation_truth_obstacle'
            marker.id = 0
            actor = actor_at(-1. if started is None else now-started,
                             'rviz_crossing' if args.scene == 'crossing' else 'empty')
            marker.action = Marker.DELETE if actor is None else Marker.ADD
            if actor is not None:
                x, y, radius, low, high = actor
                marker.type = Marker.CYLINDER
                marker.pose.position.x, marker.pose.position.y = x, y
                marker.pose.position.z = (low+high)/2.
                marker.pose.orientation.w = 1.
                marker.scale.x = marker.scale.y = 2.*radius
                marker.scale.z = high-low
                marker.color.r, marker.color.g, marker.color.b, marker.color.a = .9, .3, .08, .7
            actor_pub.publish(marker)
            if time.monotonic()-last_print > 15.:
                print('status=', last.get('status'), 'map_valid=', h[4] if h else None,
                      'graph_MiB=', round(rss/1024**2), flush=True)
                last_print = time.monotonic()
            time.sleep(.1)
        else:
            result['reason'] = 'viewer_closed_or_roslaunch_exited'
        result.update(last_status=last.get('status'), start_ros_time=started)
    except KeyboardInterrupt:
        result['reason'] = 'user_interrupt'
    except Exception as exc:
        result.update(reason='error', error=str(exc))
        raise
    finally:
        for subscriber in subscribers:
            subscriber.unregister()
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5)
        log.close()
        result['wall_s'] = time.monotonic()-began
        (out/'session.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()

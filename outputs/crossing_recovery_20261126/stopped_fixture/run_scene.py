#!/usr/bin/python3
"""Same numerical plant, sensor and scene for native and whole-body MPPI trials."""
import argparse
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shlex
import sys
import xml.etree.ElementTree as ET
import xmlrpc.client
import yaml

ROOT = Path('/home/h/remani_ws')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'experiments/rviz_dynamic_sim/results/overnight_20261123_2308'))
import run_vehicle_pedestrian as vehicle
from dynamic_rviz_scene import SceneTimeline
import planning_record
from crossing_original import SingleCrossing
from headon_original import StraightOncoming
SCENES = {'crossing': ('single_transverse_crossing', SingleCrossing, 95),
          'headon': ('straight_oncoming_pass', StraightOncoming, 45),
          'arm': ('arm_box', SceneTimeline, 60),
          'arm_moving': ('arm_head_on', SceneTimeline, 60)}
if (HERE/'sequence.py').is_file():
    from sequence import SequentialTraffic
    SCENES['sequence'] = ('sequence', SequentialTraffic, 95)
ROS_ENV = 'http://127.0.0.1:11466'
original_prepare = vehicle.prepare


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n')


def remap(node, source, dest):
    existing = next((r for r in node.findall('remap') if r.get('from') == source), None)
    if existing is None:
        existing = ET.SubElement(node, 'remap', {'from':source})
    existing.set('to', dest)


def native_prepare(root, params):
    # Mirror the production no-MPPI execution authority, including its stop and lease checks.
    import roslaunch
    path = ROOT/'src/remani_real_no_mppi/launch/exp0_real.launch'
    config = roslaunch.ROSLaunchConfig()
    roslaunch.XmlLoader().load(str(path), config, argv=['hardware_enabled:=false'], verbose=False)
    for name, param in config.params.items():
        if name.startswith(('/real_base_tracker/', '/native_execution/')):
            params[name] = param.value
    # Preserve the same measured-plant setup, map and scenario. Use the planner switches
    # and execution-limit configuration that actually change with use_mppi=false.
    for key in ('/remani_planner_node/mppi/enable','/mm_controller_node/controller/use_mppi_execution_limits',
                '/remani_planner_node/grid_map/isolated_mapping',
                '/mm_controller_node/fsm/capture_startup_standby',
                '/remani_planner_node/fsm/manual_restore_standby_after_goal'):
        if key in config.params:
            params[key] = config.params[key].value
    assert params['/remani_planner_node/mppi/enable'] is False
    params['/native_execution/execute'] = True  # Its sole outputs are remapped into the numerical plant.
    nodes = {n.get('name'):n for n in root.findall('node')}
    root.remove(nodes['joint_cmd_bridge'])
    remap(nodes['real_base_tracker'], '/cmd_vel', '/native_tracking/base_velocity')
    remap(nodes['remani_planner_node'], '/move_base_simple/goal', '/native_tracking/planner_goal')
    native = ET.SubElement(root, 'node', pkg='remani_real_no_mppi', type='native_execution.py',
                           name='native_execution', required='true', output='log')
    ET.SubElement(native, 'env', name='ROS_MASTER_URI', value=ROS_ENV)
    for src,dst in {'/cmd_vel':'/sim/cmd_vel', '/joint_ctrl_single':'/sim/joint_ctrl_single',
                    '/mm/joint_states':'/sim/joint_states', '/piper_execution_state':'/sim/piper_execution_state',
                    '/move_base_simple/goal':'/sim/navigation_goal'}.items():
        remap(native,src,dst)
    assert 'whole_body_mppi' not in nodes


def first_native_goal(master, now, last):
    # Require live TCP connections to both production native consumers (same source check as MPPI).
    if last is None or last[1] != 0. or not -.01 <= now-last[0] <= .15:
        return None
    try:
        uri = master.lookupNode('/dynamic_rviz_session','/remani_planner_node')[2]
        code, _, buses = xmlrpc.client.ServerProxy(uri).getBusInfo('/dynamic_rviz_session')
        graph = master.getSystemState('/dynamic_rviz_session')[2]
    except (OSError, xmlrpc.client.Error):
        return None
    readers = {b[1] for b in buses if len(b)>=6 and b[2]=='o' and b[3]=='TCPROS'
               and b[4]=='/planning/trajectory' and b[5]}
    pubs = dict(graph[0])
    if (code!=1 or not {'/mm_controller_node','/native_execution'} <= readers or
            any(pubs.get(t)!=['/native_execution'] for t in ['/sim/cmd_vel','/sim/joint_ctrl_single'])):
        return None
    return dict(progress_source_s=last[0], checked_sim_s=now, reference=last[1],
                trajectory_tcp_readers=sorted(readers), actuator_publisher='/native_execution')


def prepare_for(options, args, view, _baseline, _fixture, hold, predict):
    scene_name = SCENES[options.scene][0]
    out = original_prepare(args, view, False, scene_name, hold, predict)
    params = yaml.safe_load((out/'parameters.yaml').read_text())
    launch = ET.parse(out/'trial.launch')
    root = launch.getroot()
    info = json.loads((out/'experiment.json').read_text())
    if options.group == 'current-native':
        native_prepare(root,params)
        info['vehicle_prediction_profile'] = 'paired prediction profile; native execution from remani_real_no_mppi/exp0_real.launch'
        info['mppi_prediction_horizon_s'] = None
        info['simulation_exceptions'] = ['numerical delayed position-servo plant and synthetic MID360',
                                        'production native_execution remapped to numerical base and arm, including measured command lease']
        info['artifact_sha256'].update({str(f.relative_to(ROOT)):sha(f) for f in (
            ROOT/'src/remani_real_no_mppi/scripts/native_execution.py', ROOT/'src/remani_real_no_mppi/launch/exp0_real.launch',
            ROOT/'src/mm_remani/scripts/real_base_tracker.py')})
    display = {'visualize_search':True, 'search_vis_stride':1,
               'search_vis_max_points':150, 'search_vis_publish_interval':40}
    for key,value in display.items():
        params['/remani_planner_node/search/'+key] = value
        params['/model_vis/search/'+key] = value
    info['sampled_search_visualization'] = dict(parameters=display,
        timing_scope='Observation overhead from bounded search markers and compressed ROS bag is included for all comparison arms.')
    if options.handoff_time is not None:
        key = '/remani_planner_node/fsm/dynamic_replan_handoff_time'
        if key not in params:
            raise RuntimeError('The shared profile lacks the requested planner parameter')
        info['planner_parameter_override'] = {key:{'before':params[key], 'after':options.handoff_time}}
        params[key] = options.handoff_time
        if '/model_vis/fsm/dynamic_replan_handoff_time' in params:
            params['/model_vis/fsm/dynamic_replan_handoff_time'] = options.handoff_time
    if options.yaw_resolution is not None:
        key = '/remani_planner_node/search/yaw_resolution'
        info['diagnostic_search_yaw_resolution'] = {key:{'before':params[key],'after':options.yaw_resolution}}
        params[key] = options.yaw_resolution
        if '/model_vis/search/yaw_resolution' in params:
            params['/model_vis/search/yaw_resolution'] = options.yaw_resolution
    if options.slow_movers:
        controls = {'dynamic_enter_speed':.08,'dynamic_exit_speed':.04,'velocity_deadband':.04,
                    'minimum_dynamic_displacement':.055,'motion_history_duration':.9,
                    'minimum_motion_duration':.45,'stationary_background_maximum_speed':.035}
        changes = {}
        for name,value in controls.items():
            key = '/dynamic_obstacle_tracker/'+name
            changes[key] = {'before':params[key], 'after':value}
            params[key] = value
        info['diagnostic_slow_mover_tracker_override'] = changes
    info['comparison_group'] = options.group
    info['comparison_scene'] = options.scene
    if options.path_library:
        info['path_search_candidate'] = {'path':str(options.path_library), 'sha256':sha(options.path_library),
            'original_sha256':sha(ROOT/'devel/lib/libpath_searching.so')}
    info['comparison_runner'] = {str(f):sha(f) for f in [
        Path(__file__).resolve(), HERE/'crossing_original.py', HERE/'headon_original.py']
        + ([HERE/'sequence.py'] if options.scene=='sequence' else [])}
    for node in root.findall('node'):
        if options.path_library and node.get('name') == 'remani_planner_node':
            libraries = [str(options.path_library.parent), os.environ.get('LD_LIBRARY_PATH','')]
            ET.SubElement(node, 'env', name='LD_LIBRARY_PATH', value=':'.join(filter(None,libraries)))
        if node.get('name') == 'dynamic_rviz_simulator':
            node.set('launch-prefix',shlex.join(['/usr/bin/python3','-B',str(Path(__file__).resolve()),
                                                '--plant',options.scene]))
        if options.mppi_tree and node.get('name') == 'whole_body_mppi':
            node.set('launch-prefix',shlex.join(['/usr/bin/python3','-B',str(Path(__file__).resolve()),
                                                '--exec-mppi',str(options.mppi_tree),str(out)]))
    if options.mppi_tree:
        info['mppi_script_tree'] = str(options.mppi_tree)
        info['mppi_tree_sha256'] = tree_hashes(options.mppi_tree)
    bag = ET.SubElement(root, 'node', pkg='rosbag', type='record',
                        name=planning_record.NAME[1:], output='log', required='true',
                        args=shlex.join(['--lz4','--buffsize=32','-O',str(out/'planning.bag')] + planning_record.TOPICS))
    ET.SubElement(bag, 'env', name='ROS_MASTER_URI', value=ROS_ENV)
    info['planning_record'] = dict(file='planning.bag', topics=planning_record.TOPICS,
                                   required_tcp_topics_before_goal=sorted(planning_record.REQUIRED),
                                   helper_sha256=sha(HERE/'planning_record.py'))
    planner = {k:v for k,v in params.items() if k.startswith('/remani_planner_node/')}
    params['/model_vis/mppi/enable'] = planner['/remani_planner_node/mppi/enable']
    (out/'parameters.yaml').write_text(yaml.safe_dump(params))
    (out/'planner_params.yaml').write_text(yaml.safe_dump(planner))
    launch.write(out/'trial.launch',encoding='unicode')
    save(out/'experiment.json',info)
    return out


def tree_hashes(tree):
    files = [tree/'whole_body_mppi.py'] + sorted((tree/'mppi').glob('*.py')) + sorted((tree/'mppi').glob('*.so'))
    return {str(f.relative_to(tree)):sha(f) for f in files}


def check_search_library(master, out, candidate):
    caller = '/dynamic_rviz_session'
    uri = master.lookupNode(caller,'/remani_planner_node')[2]
    code, _, pid = xmlrpc.client.ServerProxy(uri).getPid(caller)
    if code != 1 or type(pid) is not int or pid <= 0:
        raise RuntimeError('Could not identify the local planner process')
    mappings = (Path('/proc')/str(pid)/'maps').read_text().splitlines()
    files = {line.split(maxsplit=5)[-1] for line in mappings if 'libpath_searching.so' in line}
    expected = json.loads((out/'experiment.json').read_text())['path_search_candidate']
    if files != {str(candidate)} or sha(candidate) != expected['sha256']:
        raise RuntimeError('The running planner loaded a different search library: '+str(files))
    save(out/'loaded_search_library.json', dict(planner_pid=pid,mapped_path=str(candidate),
        sha256=expected['sha256'], original_sha256=expected['original_sha256']))


def exec_mppi(tree, out, arguments):
    import rosgraph.names
    mapped = rosgraph.names.load_mappings(arguments)
    if any(mapped.get(k) != v for k,v in vehicle.VEHICLE_REMAPS.items()):
        raise RuntimeError('MPPI numerical endpoints are missing')
    master = vehicle.isolated_master()
    live = {n:master.getParam('/'+n) for n in ('remani_planner_node','mm_controller_node','whole_body_mppi','dynamic_obstacle_tracker')}
    assert live['whole_body_mppi']['simulation'] is False and live['whole_body_mppi']['arm_position_servo'] is False
    checks = tree_hashes(tree)
    if checks != json.loads((out/'experiment.json').read_text())['mppi_tree_sha256']:
        raise RuntimeError('MPPI candidate inputs changed between preparation and execution')
    target = tree/'whole_body_mppi.py'
    save(out/'runtime_vehicle_params.json',live)
    save(out/'whole_body_mppi_executed.json',dict(path=str(target),sha256=sha(target),checked=checks))
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    os.execv('/usr/bin/python3',['/usr/bin/python3','-B',str(target)]+arguments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',choices=['current-native','mppi'],required=True)
    parser.add_argument('--scene',choices=list(SCENES),required=True)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--duration',type=float)
    parser.add_argument('--mppi-tree',type=Path)
    parser.add_argument('--path-library','--planner-search-lib',type=Path,
                        help='isolated candidate libpath_searching.so for the planner process')
    parser.add_argument('--handoff-time',type=float, help='comparison-only planner replacement handoff time in seconds')
    parser.add_argument('--yaw-resolution',type=float,help='diagnostic planner yaw bin width in radians')
    parser.add_argument('--slow-movers',action='store_true',help='diagnostic low-speed tracker settings, separate from the paired comparison')
    parser.add_argument('--prepare-only',action='store_true')
    opt = parser.parse_args()
    if opt.path_library:
        opt.path_library = opt.path_library.resolve()
        if opt.group != 'mppi' or opt.path_library.name != 'libpath_searching.so' or not opt.path_library.is_file():
            parser.error('--path-library requires an existing MPPI experiment libpath_searching.so')
    if opt.handoff_time is not None and (opt.group!='mppi' or not math.isfinite(opt.handoff_time) or opt.handoff_time <=0):
        parser.error('--handoff-time requires MPPI and a positive finite value')
    if opt.yaw_resolution is not None and (opt.group!='mppi' or not math.isfinite(opt.yaw_resolution) or opt.yaw_resolution<=0):
        parser.error('--yaw-resolution requires MPPI and a positive finite angular resolution')
    if opt.mppi_tree:
        opt.mppi_tree = opt.mppi_tree.resolve()
        if opt.group != 'mppi' or not (opt.mppi_tree/'mppi/active_arm_mppi.py').is_file():
            parser.error('an MPPI script tree must contain mppi/active_arm_mppi.py')
    out = (opt.out or HERE/opt.group/opt.scene).resolve()
    out.parent.mkdir(exist_ok=True,parents=True)
    if out.exists():
        parser.error('trial path already exists: '+str(out))
    os.environ['ROS_MASTER_URI'] = ROS_ENV
    os.environ['ROS_IP'] = '127.0.0.1'
    os.environ.pop('ROS_HOSTNAME',None)
    os.environ.setdefault('ROS_HOME','/tmp/remani_dynamic_compare_ros_home')
    Path(os.environ['ROS_HOME']).mkdir(exist_ok=True,parents=True)
    def prepare(args, view, baseline, fixture, pedestrian_hold, predict):
        return prepare_for(opt,args,view,baseline,fixture,pedestrian_hold,predict)
    vehicle.prepare = prepare
    # Subscribe to real production output topics only, preserving all command paths.
    from types import SimpleNamespace
    def session_source(func):
        code = inspect.getsource(func)
        lock_attempt = 'fcntl.flock(trial_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)'
        stagger = """for attempt in range(51):
                try:
                    fcntl.flock(trial_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if attempt == 50:
                        raise
                    time.sleep(.1)"""
        if code.count(lock_attempt) != 1:
            raise RuntimeError('simulation master guard changed')
        code = code.replace(lock_attempt, stagger)
        anchor = "        start_pub = rospy.Publisher("
        addition = '''        from geometry_msgs.msg import Twist
        def observe_base(msg):
            if rospy.get_time() - last.get('base_recorded',0) >= .099:
                record('issued_base', [msg.linear.x,msg.angular.z,msg._connection_header.get('callerid')])
                last['base_recorded'] = rospy.get_time()
        def observe_joint(msg):
            if rospy.get_time() - last.get('joint_recorded',0) >= .099:
                record('issued_arm', [msg.header.stamp.to_sec(),list(msg.position),msg._connection_header.get('callerid')])
                last['joint_recorded'] = rospy.get_time()
        subscribers.extend([
            rospy.Subscriber('/sim/cmd_vel',Twist,observe_base,queue_size=10),
            rospy.Subscriber('/sim/joint_ctrl_single',JointState,observe_joint,queue_size=10),
            rospy.Subscriber('/native_execution/status',String,lambda m:record('native_execution_status',m.data),queue_size=5)])
'''
        if code.count(anchor) != 1:
            raise RuntimeError('session recorder changed')
        if opt.group == 'current-native':
            previous = """ready = (last.get('static_ready',False) and
                    now-last.get('occupied_at',-1e6) < 1. and bool(last.get('scene')))"""
            updated = """if not last.get('planner_wait_target'):
                    for planner_stdout in (out/'roslog/latest').glob('remani_planner_node-*-stdout.log'):
                        if 'from INIT to WAIT_TARGET' in planner_stdout.read_text(errors='replace'):
                            last['planner_wait_target'] = True
                ready = (last.get('planner_wait_target',False) and
                         now-last.get('dynamic_recorded',-1e6) < 1. and bool(last.get('scene')))"""
            if code.count(previous) != 1:
                raise RuntimeError('native live-map goal readiness condition changed')
            code = code.replace(previous,updated)
        return code.replace(anchor, addition + anchor)
    vehicle.inspect = SimpleNamespace(getsource=session_source)
    control_ready = first_native_goal if opt.group=='current-native' else vehicle.first_goal_connections
    def first_goal(master, now, last):
        ready = planning_record.connected(master,control_ready(master,now,last))
        if ready and opt.path_library:
            check_search_library(master,out,opt.path_library)
        return ready
    vehicle.first_goal_connections = first_goal
    sys.argv[1:] = ['--predict','--auto-start','--host-ip','127.0.0.1','--sensor-model','mid360',
                    '--scene','head_on','--group','native' if opt.group=='current-native' else 'mppi_arm',
                    '--duration',str(opt.duration or 95),'--goal-x','3','--out',str(out)]
    if opt.prepare_only:
        sys.argv.append('--prepare-only')
        vehicle.main()
    else:
        with open('/tmp/remani_dynamic_compare_20261125.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            vehicle.main()
        planning_record.audit(out)
        if not (out/'result.json').is_file() or not (out/'obstacle_appearance.json').is_file():
            raise RuntimeError('Trial lacks finished plant result or did not encounter an obstacle; see '+str(out))


if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--plant':
        import dynamic_rviz_simulator
        dynamic_rviz_simulator.SceneTimeline = SCENES[sys.argv[2]][1]
        del sys.argv[1:4]
        vehicle.plant()
    elif len(sys.argv)>1 and sys.argv[1]=='--exec-mppi':
        exec_mppi(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[5:])
    else:
        main()

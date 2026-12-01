"""Read the running recorders' receive counters without subscribing to vehicle data."""
import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import xmlrpc.client

meta = Path(__file__).resolve().parent
session = json.loads((meta/'session_recorders.json').read_text())
caller = '/remani_recording_receipt'
master = xmlrpc.client.ServerProxy(session['master'])
socket.setdefaulttimeout(2)
vehicle_nodes = {'/whole_body_mppi','/remani_planner_node','/dynamic_obstacle_tracker','/robot_self_filter',
                 '/mm_controller_node','/real_base_controller','/laserMapping','/piper_ctrl_single_node'}
continuous = ['/livox/lidar','/livox/imu','/cloud_registered','/velodyne_points','/dynamic_points',
              '/mppi/collision_snapshot','/mppi/status','/odom','/my_car_vel','/joint_states_single','/mm/joint_states','/tf']
continuous.append('/livox/lidar_no_ground')
events = ['/mppi/prediction_rollouts','/planning/safety_speed_limit','/move_base_simple/goal','/planning/trajectory','/planning/start','/planning/finish',
          '/mm_controller_node/trajectory_progress','/cmd_vel','/joint_ctrl_single','/tracking_fault',
          '/planning/mppi_refresh_request','/planning/mppi_base_obstruction',
          '/dynamic_points/map_observed_surfaces','/remani_planner_node/kinoastar/path',
          '/remani_planner_node/init_waypoints','/remani_planner_node/optimal_waypoints']
def save(name, obj):
    dest=meta/name; tmp=dest.with_suffix(dest.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n'); tmp.replace(dest)
def capture():
    for name,cmd in [('vehicle-live-parameters.yaml',['rosparam','dump',str(meta/'vehicle-live-parameters.tmp')]),
                     ('vehicle-live-nodes.txt',['rosnode','list']),('vehicle-live-topics.txt',['rostopic','list','-v'])]:
        try:
            result=subprocess.run(cmd,capture_output=True,timeout=8,check=True)
            if cmd[0]=='rosparam': (meta/'vehicle-live-parameters.tmp').replace(meta/name)
            else: (meta/name).write_bytes(result.stdout)
        except (OSError,subprocess.SubprocessError) as exc:
            print('snapshot',name,str(exc),flush=True)

    live = {}
    for name in sorted(vehicle_nodes):
        try:
            api = master.lookupNode(caller, name)
            if api[0] != 1:
                continue
            pid = xmlrpc.client.ServerProxy(api[2]).getPid(caller)[2]
            detail = {'uri':api[2], 'pid':pid}
            if api[2].split('/')[2].split(':')[0] in (session['ip'],socket.gethostname(),os.environ.get('ROS_HOSTNAME')):
                proc = Path('/proc')/str(pid)
                if (proc/'cmdline').is_file():
                    detail['argv'] = (proc/'cmdline').read_bytes().decode(errors='replace').split('\x00')
            live[name] = detail
        except (OSError, ValueError, xmlrpc.client.Error, AttributeError) as exc:
            live[name] = {'error':str(exc)}
    save('vehicle-live-runtime.json', live)

previous={}
snapshot_taken=False
last_log=0
prior_mode=None
stamp=meta.parent.name.removeprefix('real_test_') if hasattr(str,'removeprefix') else meta.parent.name[len('real_test_'):]
while True:
    recorders=session['recorder_pids']
    alive={k:p for k,p in recorders.items() if (Path('/proc')/str(p)/'cmdline').is_file() and
           os.fsencode(str(meta.parent)) in (Path('/proc')/str(p)/'cmdline').read_bytes()}
    if not alive: break
    now=time.time()
    try:
        state=master.getSystemState(caller)[2]
        pubs=dict(state[0]);sub=dict(state[1])
        present=sorted(vehicle_nodes & {node for nodes in pubs.values() for node in nodes})
        received={}; connected=set(); names={}; errors=[]
        for tag, pid in alive.items():
            name='/rt_'+tag+'_'+stamp.replace('-','_')
            try:
                code,_,uri=master.lookupNode(caller,name)
                if code!=1:continue
                node=xmlrpc.client.ServerProxy(uri)
                if node.getPid(caller)[2]!=pid:continue
                raw=node.getBusStats(caller)
                if len(raw)==3 and isinstance(raw[0],int):raw=raw[2]
                received[tag]={t:sum(max(0,int(c[1])) for c in conns) for t,conns in raw[1]}
                connected.update(c[4] for c in node.getBusInfo(caller)[2] if len(c)>5 and c[2]=='i' and c[5])
                names[tag]=name
            except (OSError,ValueError,xmlrpc.client.Error) as ex:errors.append([tag,str(ex)])
        totals={t:max((stats.get(t,0) for stats in received.values()),default=0) for t in continuous+events}
        growing=[t for t,v in totals.items() if t in previous and v>previous[t]]
        absent=[t for t in continuous if t not in growing]
        ready=(len(names)==3 and len(present)==len(vehicle_nodes) and not absent)
        report=dict(at=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
                    status='streams_verified' if ready else 'receiving' if growing else 'waiting',
                    vehicle_nodes=present,missing_nodes=sorted(vehicle_nodes-set(present)),recorder_pids=alive,
                    received_bytes=totals,growing=growing,continuous_not_growing=absent,errors=errors,
                    event_publishers={t:pubs.get(t,[]) for t in events},
                    events_connected=sorted(set(events)&connected),
                    events_recorder_subscribed=[t for t in events if set(sub.get(t,[]))&set(names.values())],
                    active_file_bytes={p.name:p.stat().st_size for p in meta.parent.glob('*.bag.active')})
        save('live_receipt.json',report)
        if prior_mode!=report['status'] or now-last_log>=10:
            with (meta/'readiness_timeline.jsonl').open('a') as f:f.write(json.dumps(report,ensure_ascii=False)+'\n')
            last_log=now;prior_mode=report['status']
        if not snapshot_taken and len(present)==len(vehicle_nodes):
            save('vehicle-live-connections.json',state)
            capture();snapshot_taken=(meta/'vehicle-live-parameters.yaml').is_file()
        previous=totals
    except (OSError,ValueError,xmlrpc.client.Error) as exc:
        print(datetime.datetime.now().isoformat(),str(exc),flush=True)
    time.sleep(3)

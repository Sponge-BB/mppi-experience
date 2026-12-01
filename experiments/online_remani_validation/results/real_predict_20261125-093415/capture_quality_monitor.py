"""Read-only telemetry for the recorders in this real-robot capture."""
import collections
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import time
import xmlrpc.client

import psutil
import rosbag

OUT = Path(__file__).resolve().parent
START = json.loads((OUT / 'recorder_start.json').read_text())
CALLER = '/real_capture_quality_observer'
MASTER = START['master']
assert MASTER.rstrip('/') == 'http://192.168.137.107:11311'
socket.setdefaulttimeout(1.2)
PARAMETERS = ['/use_sim_time', '/remani_planner_node', '/mm_controller_node', '/whole_body_mppi',
              '/piper_ctrl_single_node', '/robot_self_filter', '/fastlio_to_odom',
              '/dynamic_obstacle_tracker', '/real_base_controller', '/passthrough_z', '/mppi_prediction_visualizer']
TOPICS = {t for r in START['recorders'] for t in r['topics']}
REQUIRED = ['/real_base_controller', '/piper_ctrl_single_node', '/whole_body_mppi',
            '/remani_planner_node', '/laserMapping', '/dynamic_obstacle_tracker']

def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')

def dump(path, obj):
    destination = OUT / path
    temp = destination.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    temp.replace(destination)

def append(path, obj):
    with (OUT / path).open('a') as log:
        log.write(json.dumps(obj, ensure_ascii=False, separators=(',', ':')) + '\n')

def scrub(obj):
    if isinstance(obj, dict):
        return {k: scrub(v) for k,v in obj.items()
                if not re.search(r'(password|credential|secret|private_key|access_token|api_key|auth_token)', k, re.I)}
    if isinstance(obj, list):
        return [scrub(v) for v in obj]
    return obj

def observer():
    processes = {}
    for r in START['recorders']:
        p = psutil.Process(r['pid'])
        assert r['node'].strip('/') in ' '.join(p.cmdline())
        processes[r['tag']] = p
    dump('quality_monitor.json', {'pid':os.getpid(), 'start_time':stamp(),
         'process_create_time':psutil.Process().create_time(), 'recorder_process_create_times':
         {k:v.create_time() for k,v in processes.items()}, 'master':MASTER,'period_s':5,
         'bus_counters':'raw per-link ROS Noetic roscpp subscriber stats: connection ID, received bytes, received messages, queue drops, implementation-specific fifth field; 32-bit counters may wrap or reset',
         'graph':'publisher registration and a connected link can precede a message; sealed_topic_counts are read directly from recorder indexes'})
    graph_before = params_before = None
    sealed = {}
    master = xmlrpc.client.ServerProxy(MASTER)
    latest = OUT / 'quality_latest.json'
    idx = json.loads(latest.read_text())['sample'] if latest.is_file() else 0
    while True:
        idx += 1
        began = time.monotonic()
        stamp_s = stamp()
        sample = {'time':stamp_s, 'wall_ns':time.time_ns(), 'monotonic_ns':time.monotonic_ns(),
                  'sample':idx,'recorders':{},'errors':[], 'free_bytes':shutil.disk_usage(OUT).free}
        try:
            g = master.getSystemState(CALLER)
            if g[0]!=1:
                raise RuntimeError(g[1])
            graph = [{topic:sorted(nodes) for topic,nodes in section} for section in g[2]]
            pubs, subs, services = graph
            present = set(n for d in (pubs,subs,services) for ns in d.values() for n in ns)
            sample['hardware_nodes_present'] = {name:name in present for name in REQUIRED}
            if graph != graph_before:
                append('quality_graph.jsonl',{'time':stamp_s,'publishers':pubs,'subscribers':subs,
                                             'services':services})
                graph_before = graph
            params = {}
            for key in PARAMETERS:
                code, msg, val = master.getParam(CALLER,key)
                if code==1:
                    params[key] = scrub(val)
            if params != params_before:
                dump('quality_params_%04d.json' % idx, {'time':stamp_s,'params':params})
                params_before=params
            sample['piper_fixed_vel'] = params.get('/piper_ctrl_single_node',{}).get('fixed_vel')
            sample['mppi_rate_hz'] = params.get('/whole_body_mppi',{}).get('rate_hz')
            sample['mppi_deadline_s'] = params.get('/whole_body_mppi',{}).get('deadline_s')
        except Exception as exc:
            sample['errors'].append('master: '+str(exc))
            pubs, subs = {}, {}
        any_alive=False
        for rec in START['recorders']:
            node, tag = rec['node'],rec['tag']
            proc = processes[tag]
            alive = proc.is_running() and proc.status()!=psutil.STATUS_ZOMBIE
            any_alive |= alive
            state = {'pid':proc.pid,'alive':alive,'registered_subscriptions':
                     sum(node in ns for ns in subs.values()),
                     'topics_with_registered_publishers':[t for t in rec['topics'] if pubs.get(t)]}
            sample['recorders'][tag]=state
            if alive:
                try:
                    state['rss'] = proc.memory_info().rss
                    code,msg,uri=master.lookupNode(CALLER,node)
                    if code!=1:
                        raise RuntimeError(msg)
                    data=xmlrpc.client.ServerProxy(uri).getBusStats(CALLER)
                    if isinstance(data[0],int):
                        code,msg,data=data
                        if code!=1:
                            raise RuntimeError(msg)
                    counters = {topic:links for topic,links in data[1] if links}
                    state['receive_connections_raw'] = counters
                    state['topics_with_received_messages'] = [t for t,links in counters.items() if any(len(v)>2 and (v[2]&0xffffffff)>0 for v in links)]
                except Exception as exc:
                    state['sample_error'] = str(exc)
        commands=[]
        for proc in psutil.process_iter(['pid','name','cmdline','create_time']):
            args=proc.info['cmdline'] or []
            if proc.info['name'] not in ('python3','roslaunch') or not any(Path(t).name=='roslaunch' for t in args[:2]):
                continue
            if not any(Path(t).name in ('exp0_real.launch','exp0_real_predict.launch','msg_MID360.launch','fastlio_localize_remani.launch') for t in args):
                continue
            commands.append({'pid':proc.pid, 'process_start':proc.info['create_time'],
                             'argv':[t if not re.search('pass(word)?|secret|token|private.key|credential',t,re.I)
                                     else '[redacted]' for t in args]})
        sample['real_launch_processes']=commands
        for path in sorted(OUT.glob('*.bag')):
            if path.name in sealed:
                continue
            try:
                with rosbag.Bag(str(path),'r',skip_index=True) as bag:
                    topics=collections.Counter()
                    for chunk in bag._chunks:
                        for conn,count in chunk.connection_counts.items():
                            topics[bag._connections[conn].topic]+=count
                    sealed[path.name]={'size_bytes':path.stat().st_size, 'total_messages':bag.get_message_count(),
                                       'topic_messages':dict(topics)}
                dump('quality_closed_segments.json',sealed)
            except Exception as exc:
                sample['errors'].append(path.name+': '+str(exc))
        active={}
        for path in OUT.glob('*.bag.active'):
            try:
                active[path.name]=path.stat().st_size
            except FileNotFoundError:
                pass
        sample['active_segments']=active
        sample['sealed_segments']=len(sealed)
        append('quality_samples.jsonl',sample)
        dump('quality_latest.json',sample)
        if not any_alive:
            dump('quality_stopped.json',{'time':stamp(),'reason':'all_recorders_exited','samples':idx})
            return
        time.sleep(max(0,5-(time.monotonic()-began)))

if __name__ == '__main__':
    observer()

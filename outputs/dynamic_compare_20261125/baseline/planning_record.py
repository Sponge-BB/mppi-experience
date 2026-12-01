"""Lightweight RViz planning evidence shared by the launch recorder and legacy queued trials."""
from pathlib import Path
import subprocess
import time
import signal
import xmlrpc.client

PLANNER = '/remani_planner_node/'
TOPICS = [
    '/clock', '/tf', '/tf_static', '/sim/odom', '/sim/urdf_joint_states', '/sim/scene_status',
    '/sim/obstacle_marker', '/sim/measured_path','/sim/navigation_goal','/planning/trajectory',
    '/planning/safety_speed_limit','/mm_controller_node/trajectory_progress','/mppi/predicted_base',
] + [PLANNER+s for s in ('goal_point','global_traj','global_traj_array','init_ctrl_pts','init_waypoints',
       'init_debug_list','optimal_waypoints','optimal_ctrl_pts','a_star_list','failed_list',
       'kinoastar/path','kinoastar/local_start_goal','kinoastar/search_nodes','optmizing_traj')]
NAME = '/planning_geometry_recorder'
REQUIRED = {'/planning/trajectory',PLANNER+'global_traj',PLANNER+'init_waypoints',PLANNER+'optimal_waypoints',PLANNER+'kinoastar/search_nodes'}


def connected(master,ready):
    if not ready:
        return None
    caller = '/dynamic_rviz_session'
    try:
        uri = master.lookupNode(caller, '/remani_planner_node')[2]
        code, _, bus = xmlrpc.client.ServerProxy(uri).getBusInfo(caller)
        dest = {entry[4] for entry in bus if len(entry)>=6 and entry[1]==NAME and
                entry[2]=='o' and entry[3]=='TCPROS' and entry[5]}
    except (OSError, xmlrpc.client.Error):
        return None
    if code!=1 or not REQUIRED <= dest:
        return None
    return dict(ready, bag_tcp_topics=sorted(dest))


def watch(root):
    master=xmlrpc.client.ServerProxy('http://127.0.0.1:11466')
    seen=set()
    end=time.monotonic()+1800
    while time.monotonic()<end:
        try:
            code,_,out=master.getParam('/comparison_bag_observer','/dynamic_rviz_simulator/out')
            if code!=1:
                time.sleep(.15)
                continue
            out=Path(out).resolve()
            if (root not in out.parents or out in seen or not (out/'trial.launch').exists() or
                NAME[1:] in (out/'trial.launch').read_text() or (out/'result.json').exists()):
                time.sleep(.2)
                continue
            if any(out.glob('planning.bag*')):
                seen.add(out)
                continue
            seen.add(out)
            with (out/'planning_recorder.log').open('w') as log:
                proc=subprocess.Popen(['rosrun','rosbag','record','--lz4','--buffsize=32',
                                      '-O',str(out/'planning.bag'),*TOPICS,'__name:='+NAME[1:]],
                                      stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                with (out/'planning_recorder.origin').open('w') as origin:
                    origin.write('Observer attached to an already queued run. First plan coverage verified against control_events.jsonl, and topic inventory after close.\n')
                try:
                    cutoff=time.monotonic()+150
                    while proc.poll() is None and not (out/'result.json').exists() and time.monotonic()<cutoff:
                        time.sleep(.12)
                finally:
                    if proc.poll() is None:
                        proc.send_signal(signal.SIGINT)
                        try:
                            proc.wait(timeout=12)
                        except subprocess.TimeoutExpired:
                            proc.terminate()
                            proc.wait(timeout=4)
                print('Recorded planner geometry for',out,flush=True)
        except (OSError,ValueError,xmlrpc.client.Error,subprocess.SubprocessError):
            time.sleep(.15)
def audit(out):
    import json
    import rosbag
    from collections import Counter
    path=out/'planning.bag'
    if not path.exists() or (out/'planning.bag.active').exists():
        raise RuntimeError('the planning bag is not finalized: '+str(out))
    summary={}
    recorded=[]
    first_add=None
    with rosbag.Bag(str(path)) as bag:
        types=bag.get_type_and_topic_info().topics
        for topic in TOPICS:
            info=types.get(topic)
            summary[topic]=dict(count=0, first_s=None, last_s=None, first_geometry_s=None)
            if info is None:
                continue
            item=summary[topic]
            item.update(count=info.message_count,type=info.msg_type)
            connections = list(bag._get_connections(topics=[topic]))
            indices=list(bag._get_entries(connections=connections))
            if indices:
                item.update(first_s=indices[0].time.to_sec(), last_s=indices[-1].time.to_sec())
            if topic.startswith(PLANNER) and 'Marker' in info.msg_type:
                for _,m,t in bag.read_messages(topics=[topic]):
                    markers=getattr(m,'markers',[m])
                    n=sum(len(q.points) for q in markers if q.action==q.ADD)
                    if n:
                        item.update(first_geometry_s=t.to_sec(),first_geometry_points=n)
                        break
            if topic=='/planning/trajectory':
                for _,m,t in bag.read_messages(topics=[topic]):
                    recorded.append((m.action,m.trajectory_id,m.header.stamp.to_nsec(),len(m.trajectory)))
                    if m.action==m.ACTION_ADD and m.trajectory and first_add is None:
                        first_add=t.to_sec()
        start,end=bag.get_start_time(),bag.get_end_time()
        compression=bag.get_compression_info().compression
    expected=[]
    for line in (out/'control_events.jsonl').open():
        try: e=json.loads(line)
        except ValueError: continue
        if e['kind']=='execution_reference':
            v=e['data']
            expected.append((v['action'],v['id'],v['stamp_ns'],v['pieces']))
    missing=list((Counter(expected)-Counter(recorded)).elements())
    stage={'front_search': summary[PLANNER+'kinoastar/search_nodes']['first_geometry_s'],
           'initial_waypoints': summary[PLANNER+'init_waypoints']['first_geometry_s'],
           'global_route': summary[PLANNER+'global_traj']['first_geometry_s'],
           'optimized_waypoints': summary[PLANNER+'optimal_waypoints']['first_geometry_s'],
           'first_whole_body_add':first_add}
    initial_complete=(first_add is not None and all(t is not None and t <= first_add+.30
                      for k,t in stage.items() if k in ('front_search','initial_waypoints','optimized_waypoints')))
    data=dict(bag='planning.bag', finalized=True, active_file_exists=False, compression=compression,
              start_s=start,end_s=end,bytes=path.stat().st_size,topics=summary,
              stages_first_s=stage, initial_planning_geometry=initial_complete,
              reference_events_recorded=len(recorded),reference_events_from_controller_log=len(expected),
              missing_reference_events=missing,presentation_ready=bool(initial_complete and expected and not missing))
    (out/'planning_bag_metadata.json').write_text(json.dumps(data,indent=2)+'\n')
    return data


if __name__=='__main__':
    import sys
    if len(sys.argv)==3 and sys.argv[1]=='--audit':
        audit(Path(sys.argv[2]).resolve())
    else:
        watch(Path('/home/h/remani_ws/outputs/dynamic_compare_20261125'))

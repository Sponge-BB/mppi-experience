"""Replay only the real marker node using genuine recorded MPPI packets, on a private master."""
from contextlib import ExitStack
from pathlib import Path
from xmlrpc.client import ServerProxy
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
import rosbag
import rospy
import yaml
from std_msgs.msg import Float64MultiArray
from visualization_msgs.msg import Marker, MarkerArray

HERE = Path(__file__).resolve().parent
WS = HERE.parents[2]
PACKAGE = WS / 'src/mm_remani'
BAG = (Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else
       WS / 'outputs/rviz_five_20261201/runs/crossing/planning.bag')
sys.path.insert(0, str(PACKAGE / 'scripts/mppi'))
from prediction_visualization import decode_prediction


def wait(probe, seconds=8):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            value = probe()
            if value:
                return value
        except ConnectionError:
            pass
        time.sleep(.01)
    raise RuntimeError('Timed out waiting for ' + str(probe))


def positions(marker):
    return np.array([(p.x, p.y, p.z) for p in marker.points])


def main():
    profile = yaml.safe_load((PACKAGE/'rviz/real_predict.rviz').read_text())
    vis_topics = {d.get('Marker Topic') for d in profile['Visualization Manager']['Displays'] if d.get('Enabled')}
    assert {'/mppi/search_markers', '/mppi/prediction_markers'} <= vis_topics
    params = yaml.safe_load((BAG.parent/'planner_params.yaml').read_text())
    extent = max(row[0] + row[3] for row in params['/remani_planner_node/mm/fixed_collision_spheres'])
    packets = {'search': {}, 'prediction': {}}
    with rosbag.Bag(str(BAG)) as bag:
        for topic, msg, _ in bag.read_messages(['/mppi/search_rollouts','/mppi/prediction_rollouts']):
            stream = 'search' if 'search' in topic else 'prediction'
            d = decode_prediction(msg.data)
            packets[stream][d['stamp']] = (msg, d)
    mixed = []
    for t, (_, d) in packets['search'].items():
        pred = packets['prediction'].get(t)
        if pred and pred[1]['status'] == 1 and len(pred[1]['selected']) and d['valid'].any() and not d['valid'].all():
            mixed.append((np.linalg.norm(np.ptp(d['candidates'][:,-1,:2],axis=0)),t))
    spread, sample = max(mixed)
    selected_pkt, selected = packets['prediction'][sample]
    search_pkt, search = packets['search'][sample]
    empty = next(m for t,(m,d) in packets['search'].items() if t>sample and not len(d['valid']))
    rejected = next(m for t,(m,d) in packets['prediction'].items() if t>sample and d['status']==0)
    with tempfile.TemporaryDirectory(prefix='rviz-search-check-') as root, ExitStack() as stack:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        uri = f'http://127.0.0.1:{port}'
        os.environ.update(ROS_HOME=root, ROS_MASTER_URI=uri, ROS_IP='127.0.0.1', ROS_LOG_DIR=root, PYTHONDONTWRITEBYTECODE='1')
        os.environ.pop('ROS_HOSTNAME',None)
        def start(args, log):
            f = stack.enter_context((HERE/log).open('w'))
            p = subprocess.Popen(args,start_new_session=True,stdout=f,stderr=f)
            def stop():
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGINT)
                    try:
                        p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid,signal.SIGTERM)
                        p.wait(timeout=5)
            stack.callback(stop)
            return p
        start(['roscore','-p',str(port)],'master.log')
        master = ServerProxy(uri)
        wait(lambda: master.getPid('/evidence')[0] == 1)
        rospy.init_node('isolated_rviz_subscriber',disable_signals=True)
        stack.callback(rospy.signal_shutdown, 'offline evidence complete')
        for name,val in params.items():
            if name.startswith('/remani_planner_node/mm/') or name in ('/remani_planner_node/optimization/ground_safe_dis','/remani_planner_node/dynamic_point_flow/topic'):
                rospy.set_param(name, val)
        for name in ('show_on_planner_route','show_candidate_search'):
            rospy.set_param('/mppi_prediction_visualizer/'+name,True)
        start(['rosrun','mm_remani','mppi_prediction_visualizer.py'],'visualizer.log')
        output = {key:[] for key in packets}
        publishers = {}
        for key in output:
            stack.callback(rospy.Subscriber(f'/mppi/{key}_markers',MarkerArray,output[key].append,queue_size=10).unregister)
            publishers[key] = rospy.Publisher(f'/mppi/{key}_rollouts',Float64MultiArray,queue_size=1)
        wait(lambda: all(p.get_num_connections() for p in publishers.values()))

        def publish(stream, msg, condition):
            output[stream].clear()
            # Keep all candidate/selected states and validity bits byte-for-byte; rewrite only time
            # because the historical ROS times expired in the new private master.
            fields = list(msg.data)
            fields[2] = rospy.get_time()
            publishers[stream].publish(Float64MultiArray(data=fields))
            return wait(lambda: next((m for m in list(output[stream]) if condition(m.markers)),None))
        rays = publish('search',search_pkt,lambda m: any(a.type==Marker.SPHERE_LIST and a.action==Marker.ADD for a in m))
        choice = publish('prediction',selected_pkt,lambda m: any(a.ns=='mppi_selected_front' and a.action==Marker.ADD for a in m))
        by_key = {(m.ns,m.id):m for m in rays.markers}
        for flag, name in ((True,'feasible'),(False,'infeasible')):
            ns = 'mppi_candidates_'+name
            group = search['candidates'][search['valid']==flag]
            expected = group[:,-1,:2] + extent*np.c_[np.cos(group[:,-1,2]), np.sin(group[:,-1,2])]
            np.testing.assert_allclose(positions(by_key[ns,1])[:,:2],expected)
            count = len(group)*(group.shape[1]-1)*2
            np.testing.assert_allclose(positions(by_key[ns,0])[:count:2,:2],group[:,:-1,:2].reshape(-1,2))
        by_name = {m.ns:m for m in choice.markers}
        s = selected['selected']
        np.testing.assert_allclose(positions(by_name['mppi_selected_base'])[:,:2],s[:,:2])
        np.testing.assert_allclose(positions(by_name['mppi_selected_front'])[:,:2],s[:,:2]+extent*np.c_[np.cos(s[:,2]),np.sin(s[:,2])])
        publish('prediction',rejected,lambda m: any(a.action==Marker.DELETEALL for a in m))
        blank = publish('search',empty,lambda m: len(m)==4 and all(a.action==Marker.DELETE for a in m))
        nodes = {topic for topic, nodes in master.getSystemState('/evidence')[2][0] if '/mppi_prediction_visualizer' in nodes}
        assert nodes == {'/mppi/search_markers','/mppi/prediction_markers','/mppi/predicted_arm','/mppi/predicted_base','/remani_planner_node/global_traj_array','/rosout'}, nodes
        proof = dict(bag=BAG.name,real_profile_enabled=True,recorded_stamp=sample,
                     feasible=int(search['valid'].sum()),rejected=int((~search['valid']).sum()),
                     candidate_end_spread_m=float(spread),front_extent_m=extent,selected_steps=len(s),
                     selected_unissued_packet_cleared=True,empty_search_deleted_ids=len(blank.markers),
                     all_candidate_and_selected_xy_match=True,display_only_node_publishers=sorted(nodes))
        (HERE/'result.json').write_text(json.dumps(proof,indent=2)+'\n')
        print(json.dumps(proof))


if __name__ == '__main__':
    main()

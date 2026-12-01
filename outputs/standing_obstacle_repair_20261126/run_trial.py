#!/usr/bin/python3
"""Repeat the previous stopped-person trial and its side / blocked controls on loopback."""
import json
import os
from pathlib import Path
import runpy
import shlex
import sys
import xml.etree.ElementTree as ET
import xmlrpc.client

OUT = Path(__file__).resolve().parent
WORKSPACE = OUT.parents[1]
FIXTURE = WORKSPACE / 'outputs/crossing_recovery_20261126/stopped_fixture'
os.environ.update(ROS_MASTER_URI='http://127.0.0.1:11466', ROS_IP='127.0.0.1',
                  ROS_HOME='/tmp/remani_dynamic_compare_ros_home', PYTHONDONTWRITEBYTECODE='1',
                  OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
os.environ.pop('ROS_HOSTNAME', None)
sys.path.insert(0, str(FIXTURE))
import run_scene as trials
from crossing_original import SingleCrossing


class NearLane(SingleCrossing):
    def activate(self, model, state, now):
        placed = super().activate(model, state, now)
        if placed:
            self.placement.update(stops_forever_at_y_m=-.62, description='Person stops beside the lane.')
        return placed

    def actor_at(self, now, arena=None):
        box = super().actor_at(now, arena)
        if box and box['center'][1] >= -.62:
            box['center'][1] = -.62
            box['velocity'][1] = 0.
        return box


class Blocked(SingleCrossing):
    def activate(self, model, state, now):
        placed = super().activate(model, state, now)
        if placed:
            self.placement = dict(appearance_base_pose=state[:3].tolist(),
                                  description='Full-width barrier approaches 0.3 m and stays across the arena.')
        return placed

    def actor_at(self, now, arena=None):
        if self.appearance_time is None:
            return None
        elapsed = max(0., now-self.appearance_time)
        return dict(id=1, shape='aabb', center=[self.x+max(0., .3-.20*elapsed),0.,.78],
                    size=[.38, 2.*arena[1], 1.56], velocity=[-.20 if elapsed<1.5 else 0., 0., 0.])


CASES = {'center': SingleCrossing, 'side': NearLane, 'blocked': Blocked}
for key, scene in CASES.items():
    trials.SCENES[key] = ('standing_'+key, scene, 65)
crossing_source = WORKSPACE/'outputs/dynamic_compare_20261125/baseline/crossing_original.py'
CASES['passing'] = runpy.run_path(str(crossing_source))['SingleCrossing']
trials.SCENES['passing'] = ('single_transverse_crossing', CASES['passing'], 65)
trials.planning_record.TOPICS.extend(['/mppi/status','/planning/mppi_base_obstruction','/tracking_fault',
                                     '/sim/cmd_vel','/dynamic_points','/dynamic_points/map_observed_surfaces',
                                     '/mppi/collision_snapshot'])
original_prepare = trials.prepare_for


def prepare(options, *args):
    out = original_prepare(options, *args)
    launch = ET.parse(out/'trial.launch')
    plant = next(n for n in launch.getroot().findall('node') if n.get('name')=='dynamic_rviz_simulator')
    plant.set('launch-prefix', shlex.join(['/usr/bin/python3','-B',str(Path(__file__).resolve()),'--plant',options.scene]))
    launch.write(out/'trial.launch',encoding='unicode')
    record = json.loads((out/'experiment.json').read_text())
    record['comparison_runner'][str(Path(__file__).resolve())] = trials.sha(Path(__file__).resolve())
    if options.scene == 'passing':
        record['comparison_runner'][str(crossing_source)] = trials.sha(crossing_source)
    record['map_artifacts']={str(p):trials.sha(WORKSPACE/p) for p in
                            ('devel/lib/libplan_env.so','devel/lib/mm_remani/dynamic_obstacle_tracker_node')}
    trials.save(out/'experiment.json', record)
    check_connections = trials.planning_record.connected
    def verify_map_processes(master, ready):
        live = check_connections(master,ready)
        if not live or (out/'map_deployment.json').is_file():
            return live
        verified = {}
        for node,p in zip(('/remani_planner_node','/dynamic_obstacle_tracker'),record['map_artifacts']):
            target = WORKSPACE/p
            caller = '/numerical_deployment_check'
            code,_,uri=master.lookupNode(caller,node)
            if code!=1:
                return None
            code,_,pid=xmlrpc.client.ServerProxy(uri).getPid(caller)
            if code!=1:
                return None
            mappings=(Path('/proc')/str(pid)/'maps').read_text().splitlines()
            stat=target.stat()
            if not any(len(fields)==6 and fields[5]==str(target) and int(fields[4])==stat.st_ino
                       for fields in (line.split(maxsplit=5) for line in mappings)):
                raise RuntimeError('Expected numerical process mapping missing: '+str(target))
            digest=trials.sha(target)
            if digest!=record['map_artifacts'][p]:
                raise RuntimeError('Map deployment changed while launching: '+p)
            verified[p]=dict(node=node,pid=pid,sha256=digest)
        trials.save(out/'map_deployment.json',verified)
        return live
    trials.planning_record.connected=verify_map_processes
    return out


if __name__=='__main__':
    if sys.argv[1:2] == ['--plant']:
        import dynamic_rviz_simulator
        dynamic_rviz_simulator.SceneTimeline = CASES[sys.argv[2]]
        del sys.argv[1:4]
        trials.vehicle.plant()
    else:
        trials.prepare_for = prepare
        trials.main()

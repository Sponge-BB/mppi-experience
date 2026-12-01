"""Private localhost numeric closed loop with checked experiment executable and motion replay."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import xml.etree.ElementTree as ET
from xmlrpc.client import ServerProxy

import yaml

HERE = Path(__file__).resolve()
LAB = HERE.parents[1]
WS = LAB.parents[1]
sys.path.insert(0, str(LAB / 'fixtures'))
import run_three
import traffic

suite = run_three.trial
sha = suite.sha
scene = os.environ['ISO_SCENE']


def prepare(options, args, *others):
    out = (traffic.prepare if scene == 'combined' else run_three.prepare)(options, args, *others)
    scope = os.environ['ISO_PLANNER']
    info = json.loads((out / 'experiment.json').read_text())
    info['experiment_scene'] = scene
    info['reproduction_command'] = shlex.join(['bash',str((LAB/'runner/run.sh').relative_to(WS)),out.name,scene,str(options.duration),scope,os.environ['ISO_MPPI']])
    expected = {}
    if scope == 'parent':
        target = WS / 'devel/lib/remani_planner/remani_planner_node'
    else:
        src = Path(scope).resolve()
        if not src.is_file() or LAB not in src.parents or src.name != 'remani_planner_node':
            raise ValueError('invalid isolated planner candidate ' + str(src))
        frozen = out / 'frozen_planner'
        frozen.mkdir()
        target = frozen / src.name
        shutil.copy2(src, target)
        for lib in src.parent.parent.glob('*.so*'):
            if lib.is_file():
                shutil.copy2(lib, frozen / lib.name)
                expected[lib.name] = sha(frozen / lib.name)
        assert expected, 'isolated planner has no corresponding shared libraries'
        xml=ET.parse(out/'trial.launch')
        node=next(n for n in xml.getroot().findall('node') if n.get('name')=='remani_planner_node')
        node.set('launch-prefix', shlex.join(['/usr/bin/python3','-B',str(HERE),'--planner',str(out)]))
        ET.SubElement(node, 'env', name='LD_LIBRARY_PATH', value=str(frozen)+':'+os.environ.get('LD_LIBRARY_PATH',''))
        xml.write(out/'trial.launch',encoding='unicode')
    observer = os.environ.get('ISO_CROSSING_OBSERVER', '')
    if observer:
        path = Path(observer).resolve()
        if path != LAB/'runner/crossing_observer.py' or not path.is_file():
            raise ValueError('Invalid read-only observation fixture')
        xml = ET.parse(out/'trial.launch')
        source = out/'crossing_observer.py'
        shutil.copy2(path,source)
        observer_node = ET.SubElement(xml.getroot(),'node',name='experimental_crossing_observer',pkg='mm_remani',
                    type='mppi_prediction_visualizer.py',output='log',required='true')
        observer_node.set('launch-prefix',shlex.join(['/usr/bin/python3','-B',str(source)]))
        ET.SubElement(observer_node,'env',name='ROS_MASTER_URI',value=suite.ROS_ENV)
        recorder = next(n for n in xml.getroot().findall('node') if n.get('name')=='planning_geometry_recorder')
        topics = shlex.split(recorder.get('args'))
        observation_topics=['/experiment/crossing_yield_hint','/dynamic_points/map_observed_surfaces','/dynamic_points','/sim/navigation_goal','/sim/odom']
        if scene == 'crossing' and out.name.endswith('_repeat'):
            observation_topics.append('/sim/cloud')
        recorder.set('args',shlex.join(topics+[t for t in observation_topics if t not in topics]))
        xml.write(out/'trial.launch',encoding='unicode')
        info['experimental_observer'] = dict(path=str(source), original=str(path), sha256=sha(source),
                                              topic='/experiment/crossing_yield_hint')
        info['reproduction_command'] = 'ISO_CROSSING_OBSERVER='+shlex.quote(str(path))+' '+info['reproduction_command']
    info['isolated_executable'] = dict(path=str(target),binary_sha256=sha(target),library_sha256=expected)
    if scene in ('mirror','stopped'):
        params = yaml.safe_load((out/'parameters.yaml').read_text())
        cart = params['/dynamic_rviz_simulator/cart']
        if scene == 'mirror':
            cart['direction'] = -1
        else:
            cart.update(entry_time=1.38/.28-.275, ramp_time=.55,cruise_speed=0.)
        (out/'parameters.yaml').write_text(yaml.safe_dump(params))
        info['cart']=cart
    (out/'experiment.json').write_text(json.dumps(info,indent=2)+'\n')
    global working
    working=out
    return out


def check_loaded(master, now, last):
    ready=base_checker(master, now, last)
    if not ready:return None
    out=working
    experiment = json.loads((out/'experiment.json').read_text())
    if 'experimental_observer' in experiment:
        pubs,subs,_=master.getSystemState('/dynamic_rviz_session')[2]
        inbound = dict(subs)
        if '/experimental_crossing_observer' not in dict(pubs).get('/experiment/crossing_yield_hint',[]):return None
        if '/experimental_crossing_observer' not in inbound.get('/sim/navigation_goal',[]):return None
        if '/planning_geometry_recorder' not in inbound.get('/experiment/crossing_yield_hint',[]):return None
    config=experiment['isolated_executable']
    node = ServerProxy(master.lookupNode('/dynamic_rviz_session','/remani_planner_node')[2])
    pid=node.getPid('/dynamic_rviz_session')[2]
    executable = Path('/proc')/str(pid)/'exe'
    assert executable.resolve() == Path(config['path']) and sha(executable)==config['binary_sha256']
    mapped={}
    for line in (executable.parent/'maps').read_text().splitlines():
        fields=line.split(maxsplit=5)
        if len(fields)==6 and '.so' in fields[5] and fields[5].startswith('/'):
            path=Path(fields[5])
            if WS in path.parents:
                mapped[str(path)]=sha(path)
    for name,h in config['library_sha256'].items():
        assert mapped.get(str(out/'frozen_planner'/name))==h, (name,mapped)
    (out/'loaded_planner.json').write_text(json.dumps(dict(exe=str(executable.resolve()),pid=pid,libraries=mapped,sha256=sha(executable)),indent=2)+'\n')
    return ready


if sys.argv[1:2] == ['--planner']:
    out=Path(sys.argv[2]); spec=json.loads((out/'experiment.json').read_text())['isolated_executable']
    suite.vehicle.isolated_master()
    target=Path(spec['path'])
    assert target.parent==out/'frozen_planner' and sha(target)==spec['binary_sha256']
    for name,h in spec['library_sha256'].items():
        assert sha(target.parent/name)==h
    checked={str(target):sha(target),**{str(target.parent/k):v for k,v in spec['library_sha256'].items()}}
    (out/'remani_planner_node_executed.json').write_text(json.dumps(dict(path=str(target),checked=checked,sha256=sha(target)),indent=2)+'\n')
    os.execv(str(target),[str(target),*sys.argv[4:]])
else:
    suite.prepare_for=prepare
    base_checker=suite.vehicle.first_goal_connections
    suite.vehicle.first_goal_connections=check_loaded
    suite.main()

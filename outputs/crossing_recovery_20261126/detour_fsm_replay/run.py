"""Compile the live FSM decision/transaction bodies and feed the map-only B recording."""
import csv
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import yaml

repo = Path('/home/h/remani_ws')
trial = Path(sys.argv[1]).resolve()
here = Path(__file__).resolve().parent
node = repo/'src/mm_remani_planner/plan_manage/src/remani_replan_fsm.cpp'
source = node.read_text()

def block(needle):
    start = source.index(needle)
    opening = source.index('{', start)
    level = 0
    for i in range(opening, len(source)):
        level += (source[i] == '{') - (source[i] == '}')
        if level == 0:
            return source[start:i + 1]
    raise ValueError(needle)

scalar = json.loads((trial/'frozen_detour_rejoin.json').read_text())
clock = scalar['controller_progress']
state = min(csv.DictReader((trial/'state.csv').open()),key=lambda r:abs(float(r['t'])-scalar['state_elapsed']))
stamp = clock['epoch']
recordings = [json.loads(l) for l in (trial/'control_events.jsonl').open() if '"kind": "native_trajectory"' in l]
def decode(e):
    m=e['data']
    return yaml.safe_load(m) if isinstance(m,str) else m
messages = [decode(e) for e in recordings]
def header_time(m):
    s=m['header']['stamp']; return float(s['secs'])+float(s['nsecs'])*1e-9
m = next(m for m in messages if abs(header_time(m)-stamp)<1e-6)
assert m['trajectory_id']==1 and m['singul']==1 and m['trajectory']
assert all(len(piece['data'])==64 for piece in m['trajectory'])
header=[scalar['frame']['fusion'],stamp,clock['phase_at_snapshot'],clock['scale'],float(state['yaw'])]
raw = [*header, float(state['x']),float(state['y']),*[float(state['joint'+str(i)]) for i in range(1,7)],len(m['trajectory']),m['singul']]
for piece in m['trajectory']:
    raw.extend([piece['duration'],*piece['data']])
template=(here/'test.cpp.in').read_text()
for key,body in {
    'GEOMETRY':block('double remainingBaseLength(')+'\n'+block('bool sameWholeBodyEndpoint('),
    'ELIGIBILITY':block('bool REMANIReplanFSM::tryShorterDetour()'),
    'TRANSACTION':block('bool REMANIReplanFSM::runOptionalMppiReplan('),
    'ROLLBACK':block('auto finish_failed_planning_attempt =')+';',
    'ACCEPT_LENGTH':block('if (shorten_detour) {')
}.items():
    token='@'+key+'@';assert template.count(token)==1
    template=template.replace(token,body)
with tempfile.TemporaryDirectory(prefix='remani-shorter-route-') as tmp:
    path=Path(tmp);cpp=path/'replay.cpp';data=path/'recorded.txt';exe=path/'replay'
    cpp.write_text(template);data.write_text(' '.join(map(str,raw))+'\n')
    flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','roscpp'],text=True))
    recorded=(repo/'build/mm_remani_planner/plan_manage/CMakeFiles/remani_planner_node.dir/flags.make').read_text().splitlines()
    includes=shlex.split(next(line.split('=',1)[1] for line in recorded if line.startswith('CXX_INCLUDES =')))
    subprocess.run(['g++','-std=c++14','-O1','-I/usr/include/eigen3',*includes,str(cpp),*flags,'-o',str(exe)],check=True)
    result=subprocess.check_output([str(exe),str(data)],text=True)
print('FSM source SHA256',hashlib.sha256(source.encode()).hexdigest())
print('Evidence: real recorded 8-DOF old polynomial, controller phase, measured base and joints.')
print('Stubbed: whole-body obstacle predicates, synthetic candidate from splice, optimizer and final live acceptance.')
print(result,end='')

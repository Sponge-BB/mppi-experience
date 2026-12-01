"""Start an isolated production control graph, recording raw scan/track and loaded ELF hashes."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import threading
import time
import xmlrpc.client

ws = Path('/home/h/remani_ws')
root = ws/'outputs/dynamic_compare_20261125'
sys.path.insert(0,str(root/'baseline'))
import run_scene


def check_loaded(out):
    rpc=xmlrpc.client.ServerProxy('http://127.0.0.1:11466')
    end=time.monotonic()+55.
    error=None
    while time.monotonic()<end:
        try:
            if not (out/'remani_planner_node_executed.json').is_file():
                time.sleep(.3);continue
            assert rpc.getParam('/crossing_deploy_audit','/dynamic_rviz_simulator/out')[2] == str(out)
            uri=rpc.lookupNode('/crossing_deploy_audit','/remani_planner_node')[2]
            pid=xmlrpc.client.ServerProxy(uri).getPid('/crossing_deploy_audit')[2]
            maps=Path('/proc',str(pid),'maps').read_text()
            files=sorted(set(s.split()[-1] for s in maps.splitlines() if '/home/h/remani_ws/devel/lib/' in s))
            hashes={}
            for file in files:
                h=hashlib.sha256()
                with open(file,'rb') as f:
                    for buf in iter(lambda:f.read(1<<20),b''):h.update(buf)
                hashes[file]=h.hexdigest()
            assert str(ws/'devel/lib/libplan_env.so') in hashes
            assert str(ws/'devel/lib/remani_planner/remani_planner_node') in hashes
            (out/'deployed_mapping.json').write_text(json.dumps({'pid':pid,'devel_loaded_elf_sha256':hashes},indent=2)+'\n')
            return
        except (OSError,ValueError,AssertionError,xmlrpc.client.Error) as err:
            error=err;time.sleep(.3)
    print('Loaded ELF audit failed:',error,file=sys.stderr,flush=True)


out=Path(sys.argv[sys.argv.index('--out')+1]).resolve()
probe=threading.Thread(target=check_loaded,args=(out,),daemon=True)
probe.start()
field=subprocess.Popen([sys.executable,'-B',str(root/'candidates/sample_crossing_field.py'),str(out)])
try:
    run_scene.planning_record.TOPICS.extend(['/sim/cloud','/dynamic_points'])
    run_scene.main()
    probe.join(2)
    assert (out/'deployed_mapping.json').is_file()
finally:
    if field.poll() is None:
        field.terminate()
        field.wait(timeout=8)

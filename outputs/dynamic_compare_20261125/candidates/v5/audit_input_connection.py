#!/usr/bin/python3
"""Read TCPROS statistics of the production MPPI node in already-running v5 numerical trials."""
from pathlib import Path
import json
import time
import xmlrpc.client

root=Path('/home/h/remani_ws/outputs/dynamic_compare_20261125/rviz_runs')
expected={root/'v5'/s for s in ('arm_moving','crossing','headon','sequence')} | {root/'repeats'/s for s in ('v5_arm_moving_2','v5_crossing_2')}
master=xmlrpc.client.ServerProxy('http://127.0.0.1:11466');caller='/mppi_input_observation'
end=time.monotonic()+2000
def observe():
    code,_,out=master.getParam(caller,'/dynamic_rviz_simulator/out')
    if code!=1 or Path(out) not in expected:
        return
    p=Path(out);code,_,uri=master.lookupNode(caller,'/whole_body_mppi')
    if code!=1:
        return
    node=xmlrpc.client.ServerProxy(uri)
    code,_,stats=node.getBusStats(caller)
    if code!=1:return
    subscriptions={row[0]:row[1] for row in stats[1] if row[0] in ('/sim/cloud','/tf','/tf_static')}
    if len(subscriptions)!=3:return
    active=node.getBusInfo(caller)[2]
    peers={topic:sorted(set(e[1] for e in active if e[4]==topic and e[2]=='i' and e[5])) for topic in subscriptions}
    if not peers['/sim/cloud']:return
    with (p/'input_connection.jsonl').open('a') as f:
        f.write(json.dumps(dict(wall=time.time(),mppi_subscriber_buses=subscriptions,connected_peers=peers))+'\n')
while time.monotonic()<end:
    try: observe()
    except (OSError,xmlrpc.client.Error,ValueError,IndexError):pass
    if all((p/'session.json').exists() for p in expected):break
    time.sleep(3)

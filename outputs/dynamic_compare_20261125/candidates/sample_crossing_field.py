#!/usr/bin/python3
"""Save two full frames already emitted on the numerical simulation's MPPI control input."""
from pathlib import Path
import argparse
import json
import os
import threading
import time

import numpy as np
import rospy
from rospy.numpy_msg import numpy_msg
from std_msgs.msg import Float64MultiArray

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('trial',type=Path)
args=parser.parse_args()
trial=args.trial.resolve()
if os.getenv('ROS_MASTER_URI')!='http://127.0.0.1:11466':
    raise RuntimeError('Numerical loopback simulation master required')
wall_deadline=time.monotonic()+2400.
while not (trial/'obstacle_appearance.json').is_file():
    if time.monotonic()>wall_deadline:raise TimeoutError('requested trial never appeared')
    time.sleep(.3)
rospy.init_node('crossing_field_readonly',anonymous=True,disable_signals=True)
if not rospy.get_param('/use_sim_time') or rospy.get_param('/dynamic_rviz_simulator/out')!=str(trial):
    raise RuntimeError('Requested numerical trial is not the current graph')
appearance=json.loads((trial/'obstacle_appearance.json').read_text())
if appearance['placement'].get('lateral_speed_mps')!=.42:
    raise ValueError('Unexpected crossing fixture')
records=[]
for offset in (9.8,12.1):
    target=1000.+appearance['t']+offset
    while rospy.get_time()<target-.10:
        if rospy.is_shutdown() or time.monotonic()>wall_deadline:raise RuntimeError('simulation stopped')
        time.sleep(.05)
    if rospy.get_time()>target+1.:
        raise RuntimeError('sampling window already passed')
    done=threading.Event()
    packet=[]
    def capture(msg):
        a=np.asarray(msg.data)
        if packet or a.size<32 or a[4]!=1 or a[20]!=1 or a[3]<target or not np.isfinite(a[:32]).all():
            return
        cells=int(np.prod(a[5:8]))
        if a.size!=32+7*int(a[12]+a[13])+cells:
            return
        packet.append((rospy.get_time(),a.copy()))
        done.set()
    subscriber=rospy.Subscriber('/mppi/collision_snapshot',numpy_msg(Float64MultiArray),capture,
                                queue_size=1,buff_size=8*1024**2,tcp_nodelay=True)
    received=done.wait(3.)
    subscriber.unregister()
    if not received:
        raise RuntimeError('No valid full control field in sampling window')
    rx,a=packet[0]
    filename='crossing_field_'+str(len(records)+1)+'.npz'
    np.savez_compressed(trial/filename,wire=a)
    records.append(dict(file=filename,receipt=rx,fusion=a[3],elapsed_since_actor_appearance_s=a[3]-1000.-appearance['t'],
                        occupied_observation=int(a[29]),field_version=int(a[14]),dynamic_points=int(a[13])))
    (trial/'crossing_field_capture.json').write_text(json.dumps(dict(topic='/mppi/collision_snapshot',trial=str(trial),
        appearance=appearance['t'],records=records),indent=2)+'\n')
print(records)

"""Measure private localhost TCPROS handoff with paired clouds from the real bag."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

os.environ.update(ROS_HOSTNAME="127.0.0.1", ROS_IP="127.0.0.1")
import numpy as np
import rosbag,rosgraph,rospy
from sensor_msgs.msg import PointCloud2

out=Path(__file__).resolve().parent
ws=out.parents[2]
sys.path.insert(0,str(ws/'src/mm_remani/scripts'))
from velodyne_transformer import cloud_xyz,mapping_xyz_cloud
topics=['/remani_offline_benchmark/original','/remani_offline_benchmark/mapping']
N=80
if '--receive' in sys.argv:
    rospy.init_node("offline_near_return_receiver",disable_signals=True)
    def record(msg,index):
        print(index,msg.header.stamp.to_nsec(),time.perf_counter_ns(),flush=True)
    subscribers=[rospy.Subscriber(name,PointCloud2,record,callback_args=i,queue_size=2,
                                  buff_size=1024**2,tcp_nodelay=True) for i,name in enumerate(topics)]
    rospy.spin()
    sys.exit()

start=datetime.fromisoformat('2026-11-29T12:06:32+08:00').timestamp()
record=ws/'experiments/online_remani_validation/results/real_test_20261129-115953'
from collections import defaultdict
removed=defaultdict(list)
for row in csv.DictReader((out/'endpoints.csv').open()):
    if row['retained_in_map']=='False':
        removed[float(row['source_stamp'])].append([float(row['lidar_'+a]) for a in 'xyz'])
messages=[]
for path in sorted(record.glob('geometry_*.bag')):
    with rosbag.Bag(str(path)) as bag:
        for _,msg,_ in bag.read_messages(['/velodyne_points'],start_time=rospy.Time.from_sec(start),end_time=rospy.Time.from_sec(start+12.)):
            xyz=cloud_xyz(msg);keep=np.ones(len(xyz),dtype=bool)
            for pt in removed[msg.header.stamp.to_nsec()/1e9]:
                keep &= ~(xyz==pt).all(axis=1)
            messages.append([msg,mapping_xyz_cloud(msg,np.flatnonzero(keep))])
            if len(messages)>=N:break
    if len(messages)>=N:break
assert len(messages)==N
with socket.socket() as reserve:
    reserve.bind(('127.0.0.1',0));port=reserve.getsockname()[1]
os.environ['ROS_MASTER_URI']='http://127.0.0.1:%d'%port
with tempfile.TemporaryDirectory(prefix='remani-near-tcpros-') as td:
    os.environ['ROS_HOME']=td
    master=subprocess.Popen(['/opt/ros/noetic/bin/roscore','-p',str(port)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    proc=None
    try:
        deadline=time.monotonic()+12
        while True:
            try:rosgraph.Master('/remani_offline_benchmark').getPid();break
            except Exception:
                if time.monotonic()>deadline:raise TimeoutError('private master start')
                time.sleep(.05)
        rospy.init_node('offline_near_return_sender',disable_signals=True)
        pubs=[rospy.Publisher(k,PointCloud2,queue_size=2,tcp_nodelay=True) for k in topics]
        received_file=Path(td)/'received'
        with received_file.open('w') as recvfd:
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--receive'],stdout=recvfd,stderr=subprocess.DEVNULL)
            deadline=time.monotonic()+10.
            while not all(p.get_num_connections()==1 for p in pubs):
                if time.monotonic()>deadline:raise TimeoutError('two TCPROS subscribers')
                time.sleep(.03)
            sources={};tick=time.monotonic()
            for n,pair in enumerate(messages):
                for index in ((1,0) if n%2 else (0,1)):
                    msg=pair[index]
                    sources[(index,msg.header.stamp.to_nsec())]=time.perf_counter_ns()
                    pubs[index].publish(msg)
                tick+=.1;time.sleep(max(0.,tick-time.monotonic()))
            time.sleep(.3)
        received={};lags=[[],[]]
        for line in received_file.read_text().splitlines():
            idx,t,r=map(int,line.split())
            if (idx,t) in sources:
                received[idx,t]=r;lags[idx].append((r-sources[idx,t])/1e6)
        assert len(received)==2*N,(len(received),2*N)
        summary=dict(source='private loopback TCPROS, real headers and clouds, separate rospy subscriber process; alternated order, 10 Hz per topic',
                     frames_per_topic=N,received_per_topic=[len(q) for q in lags],
                     original_publish_to_deserialized_callback_ms=np.percentile(lags[0],[50,95,99]).tolist(),
                     mapping_publish_to_deserialized_callback_ms=np.percentile(lags[1],[50,95,99]).tolist())
        (out/'tcpros_benchmark.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary)
    finally:
        if proc:
            proc.terminate();proc.wait(timeout=8)
        os.killpg(master.pid,signal.SIGINT)
        try:master.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(master.pid,signal.SIGKILL);master.wait()

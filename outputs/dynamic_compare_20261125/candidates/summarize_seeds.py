#!/usr/bin/python3
"""Trace lateral extent through the actual front-end seed, optimizer and published polynomial."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import rosbag

root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'src/mm_remani/scripts'))
from mppi.native_reference import reference_polynomial

def extent(xy):
    xy=np.asarray(xy)
    return dict(y_low=round(float(xy[:,1].min()),4),y_high=round(float(xy[:,1].max()),4),
                sampled_xy_length_m=round(float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()),4),
                vertices=len(xy))

def summarize(trial):
    r=json.loads((trial/'result.json').read_text())
    start=1000.+r['start_time_s']
    kinds=('kinoastar/path','init_waypoints','init_debug_list','optimal_waypoints')
    names={'/remani_planner_node/'+k:k for k in kinds};names['/planning/trajectory']='published'
    events=[]
    with rosbag.Bag(str(trial/'planning.bag')) as bag:
        for topic,msg,when in bag.read_messages(topics=list(names)):
            k=names[topic];t=round(when.to_sec()-start,4)
            if k=='published':
                event=dict(t=t,stage=k,action=msg.action,route_stamp=msg.header.stamp.to_sec())
                if msg.action==1:
                    event.update(extent(reference_polynomial(msg,step=.02)[:,1:3]))
                events.append(event)
            else:
                for m in getattr(msg,'markers',[msg]):
                    if m.action!=0 or not m.points or (k=='kinoastar/path' and m.type!=m.LINE_STRIP):continue
                    events.append(dict(t=t,stage=k,**extent([(p.x,p.y) for p in m.points])))
    return {'all_times':'relative to start of numerical run (s)','trial':str(trial),'events':events}

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('trial',type=Path);a=ap.parse_args()
    print(json.dumps(summarize(a.trial),indent=2))

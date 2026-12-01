from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import numpy as np
import rosbag
import yaml

sys.path.insert(0,'src/mm_remani/scripts')
from mppi.native_reference import reference_polynomial


def main():
    p=Path(sys.argv[1]);r=json.loads((p/'result.json').read_text());origin=1000+r['start_time_s']
    stat={};dyn={};cloud={}
    with rosbag.Bag(str(p/'planning.bag')) as bag:
        for topic,msg,stamp in bag.read_messages(topics=['/dynamic_points','/sim/cloud']):
            s=msg.header.stamp.to_nsec(); t=s/1e9-origin; width=msg.height*msg.width
            (dyn if topic=='/dynamic_points' else cloud)[s]=width
            z=stat.setdefault(topic,{'frames':0,'points_sum':0,'nonempty':0,'nonempty_time_range_s':[],'frame_id':msg.header.frame_id,'fields':[k.name for k in msg.fields]})
            z['frames']+=1;z['points_sum']+=width
            if width:
                z['nonempty']+=1
                if not z['nonempty_time_range_s']:
                    z['nonempty_time_range_s']=[round(t,6),round(t,6)]
                else:z['nonempty_time_range_s'][-1]=round(t,6)
    st=np.genfromtxt(p/'state.csv',delimiter=',',names=True)
    events=map(json.loads,(p/'control_events.jsonl').open())
    goals=[]; traj=[]
    for e in events:
        d=e['data']
        if e['kind']=='scene' and d['goal_reached']:
            goals.append(d['sim_time_s']-r['start_time_s'])
        if e['kind']!='native_trajectory':continue
        m=yaml.safe_load(d) if isinstance(d,str) else d
        if not m['trajectory']:continue
        xy=reference_polynomial(SimpleNamespace(trajectory=[SimpleNamespace(**s) for s in m['trajectory']],singul=m['singul']))
        traj.append({'published_elapsed_s':round(e['ros_time']-origin,6),'max_abs_lateral_m':round(float(np.max(np.abs(xy[:,2]))),5)})
    h=hashlib.sha256()
    with (p/'planning.bag').open('rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):h.update(buf)
    out={'decoded_topics':stat,'nonempty_dynamic_stamps_matching_raw_scan':sum(s in cloud for s,n in dyn.items() if n),'trajectories':traj,'goal_reached':r['goal_reached'],'collision_physical':r['collision_physical'],'goal_first_reported_s':min(goals,default=None),'path_length_m':r['base_path_length_m'],'max_abs_lateral_m':float(np.max(abs(st['y']))),'minimum_physical_base_gap_m':r['min_base_box_gap_m'],'bag_bytes':(p/'planning.bag').stat().st_size,'bag_sha256':h.hexdigest()}
    assert len(traj)>0 and stat['/sim/cloud']['nonempty']>10 and stat['/dynamic_points']['nonempty']>10
    (p/'crossing_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(out,ensure_ascii=False))


if __name__=='__main__':main()

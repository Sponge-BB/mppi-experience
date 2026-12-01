"""Summarize measured motion and actual planning messages on the isolated graph."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import rosbag

dest = Path(__file__).resolve().parent
sys.path.insert(0,str(dest.parent/'standing_obstacle_repair_20261126'))
from evaluate import evaluate

def check(root):
    result=json.loads((root/'result.json').read_text())
    trial=json.loads((root/'experiment.json').read_text())
    session=json.loads((root/'session.json').read_text())
    assert trial['hardware_connected'] is False and session['hardware_connected'] is False
    assert trial['master']=='http://127.0.0.1:11466'
    files=json.loads((root/'whole_body_mppi_executed.json').read_text())['checked']
    with rosbag.Bag(str(root/'planning.bag')) as bag:
        topics=bag.get_type_and_topic_info().topics
        counts={k:topics[k].message_count for k in ('/mppi/status','/planning/trajectory','/sim/odom','/sim/cmd_vel') if k in topics}
        finish_messages=[{'stamp':stamp.to_sec(),'value':bool(msg.data),
                          'publisher':header['callerid'].decode() if isinstance(header['callerid'],bytes) else header['callerid']}
                         for _,msg,stamp,header in bag.read_messages(
                             ['/planning/finish'],return_connection_header=True)
                         if msg._type=='std_msgs/Bool']
    assert all(counts.values()) and len(counts)==4
    if trial['comparison_scene'] in ('center','side','blocked'):
        data=evaluate(root)
    else:
        data={k:result[k] for k in ['goal_reached','collision_physical','goal_position_error_m','elapsed_s','min_base_box_gap_m','min_arm_box_gap_m'] if k in result}
        data.update(reached=result['goal_reached'],collision=result['collision_physical'])
    data.update(actual_runtime=files,topics=counts,finish_messages=finish_messages)
    with (root/'state.csv').open() as f: rows=list(csv.DictReader(f))
    t=np.array([float(r['t']) for r in rows]); w=np.array([float(r['w']) for r in rows])
    a=np.array([float(r['v']) for r in rows])
    start=data.get('stopped_at_s', result.get('appearance_time_s',t[0]))
    until=data.get('first_new_route_after_stop_at_s')
    if until is None:until=start+15
    within=(t>=start)&(t<=min(start+15,until));directions=np.sign(w[within & (abs(w)>.08)])
    data['first_15s_or_new_route_reversals']=int(np.sum(directions[1:]!=directions[:-1]))
    data['first_15s_or_new_route_measured_abs_speed_median']=float(np.median(abs(a[within]))) if within.any() else None
    if data.get('passed_at_s') is not None:
        passing = (t>=start)&(t<=data['passed_at_s'])
        data['measured_abs_speed_mean_stop_to_pass_mps']=float(np.mean(abs(a[passing])))
        data['measured_abs_speed_median_stop_to_pass_mps']=float(np.median(abs(a[passing])))
    return data

if __name__=='__main__':
    for name in sys.argv[1:]:
        r=dest/name; d=check(r)
        (r/'checked_summary.json').write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
        print(name,{k:d.get(k) for k in ('reached','collision','first_10cm_lateral_after_stop_s','passed_after_stop_s','goal_error_m','first_15s_or_new_route_reversals')})

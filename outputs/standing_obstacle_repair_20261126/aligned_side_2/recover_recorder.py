"""Derive the evaluation stream from the complete ROS bag after the text observer exited."""
from pathlib import Path
import json
import rosbag
HERE=Path(__file__).resolve().parent
topics=['/mppi/status','/planning/trajectory','/sim/scene_status']
events=[]
with rosbag.Bag(str(HERE/'planning.bag')) as bag:
    bag_start,bag_end=bag.get_start_time(),bag.get_end_time()
    for topic,m,stamp in bag.read_messages(topics):
        if topic=='/mppi/status':
            d=json.loads(m.data)
            kind='mppi_full'
            data={k:d[k] for k in ('cycle_ms','state','selection','base_v','base_w') if k in d}
        elif topic=='/planning/trajectory':
            kind='native_trajectory'
            data=f'action: {m.action}'
        else:
            kind='scene'
            data=json.loads(m.data)
        events.append(dict(ros_time=stamp.to_sec(),kind=kind,data=data))
observer_end=None
with (HERE/'control_events.jsonl').open() as s:
    for line in s:
        e=json.loads(line)
        observer_end=e['ros_time']
        if e['kind']=='planner_finish':
            events.append(e)
events.sort(key=lambda e:e['ros_time'])
with (HERE/'evaluated_events_from_bag.jsonl').open('w') as s:
    for e in events:
        s.write(json.dumps(e,separators=(',',':'))+'\n')
result=json.loads((HERE/'result.json').read_text())
assert result['completed'] and bag_end+0.05>=1000.+result['simulated_s']
summary=dict(reason='外层文本观察进程以143结束。数值执行、规划器及独立ROS录包继续跑完110秒，随后只关闭这次隔离ROS。评估用整包还原的状态、命令选择和路线时刻，未改动原日志。',bag_start=bag_start,bag_end=bag_end,observer_end=observer_end,simulation_end=1000.+result['simulated_s'],events=len(events),native_finish_logged='reach goal' in (HERE/'roslog/latest/remani_planner_node-2-stdout.log').read_text())
(HERE/'recorder_recovery.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(summary)

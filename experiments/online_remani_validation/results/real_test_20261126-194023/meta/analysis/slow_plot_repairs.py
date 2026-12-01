"""Show the actual front-end waypoints and measured repair latency for goal 2."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import rosbag

here = Path(__file__).resolve().parent
run = here.parents[1]
data = json.loads((here/'slow_planner_evidence.json').read_text())
tries = data['goal2_repair_attempts']
assert len(tries)==10 and [x['attempt'] for x in tries]==list(range(1,11))
issued = data['goal_intervals'][1]['routes'][1]['route_stamp_ns']
published = []
for file in sorted(run.glob('core_*.bag')):
    with rosbag.Bag(str(file)) as b:
        for _, msg, _ in b.read_messages(topics=['/planning/trajectory']):
            if msg.action!=1 or msg.header.stamp.to_nsec()!=issued:
                continue
            for piece in msg.trajectory:
                coeff = np.array(piece.data).reshape(piece.num_dim,piece.num_order+1,order='F')
                sample = np.linspace(0,piece.duration,max(25,round(piece.duration/.025)))
                published.extend(np.column_stack([np.polyval(row,sample) for row in coeff[:2]]))
assert published
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':11,
                     'axes.spines.top':False,'axes.spines.right':False})
fig,(left,right) = plt.subplots(1,2,figsize=(12.6,6.0),gridspec_kw={'width_ratios':[1,1.1]})
fig.subplots_adjust(left=.075,right=.96,bottom=.24,top=.83,wspace=.33)
fig.suptitle('第 2 个目标 · 慢层确实向两边试过绕行', fontsize=19, y=.985)
colors=['#ce713d' if x<=3 else '#0e8790' if x<=8 else '#7563a7' for x in range(1,11)]
for attempt in tries[:9]:
    n=attempt['attempt']
    points=np.array(attempt['waypoints'][0]['world_waypoints_xy'])
    left.plot(points[:,0],points[:,1],color=colors[n-1],lw=1,alpha=.72,ls='--',marker='o',ms=3.5)
p=np.array(published)
left.plot(p[:,0],p[:,1],color='#152f4a',lw=2.8)
left.set_aspect('equal',adjustable='box')
left.set_xlabel('世界坐标 X（米）');left.set_ylabel('世界坐标 Y（米）')
left.set_title('规划器输出的候选路点及正式新路线',fontsize=13)
left.grid(alpha=.15)
left.legend(handles=[Line2D([],[],color=colors[0],ls='--',marker='o',ms=4,label='第1–3轮草案'),
 Line2D([],[],color=colors[3],ls='--',marker='o',ms=4,label='第4–8轮草案'),
 Line2D([],[],color=colors[8],ls='--',marker='o',ms=4,label='第9轮草案'),
 Line2D([],[],color='#152f4a',lw=3,label='第10轮正式发布')],loc='lower center',bbox_to_anchor=(.5,-.31),ncol=2,frameon=False,fontsize=9)
for i,a in enumerate(tries):
    seed=a['waypoints'][0]['since_attempt_began_s']
    total=float(re.search(r'wall=([\d.]+)ms',a['outcome_log'])[1])/1000
    right.barh(i,seed,color='#337c82',height=.6)
    right.barh(i,total-seed,left=seed,color='#b1d1d1',height=.6)
    right.text(total+.014,i,f'{total:.2f}',va='center',fontsize=9)
right.axvline(.65,lw=1.7,ls='--',color='#9b351f')
right.set_yticks(range(10));right.set_yticklabels([f'第 {i} 轮' for i in range(1,11)])
right.invert_yaxis();right.set_xlim(0,1.30)
right.set_xlabel('从本轮开始计算的耗时（秒）');right.grid(axis='x',alpha=.15)
right.set_title('从开始修路到本轮给出结果',fontsize=13)
right.legend(handles=[Patch(color='#337c82',label='至第一组草案路点'),Patch(color='#b1d1d1',label='此后到结果'),
                      Line2D([],[],ls='--',color='#9b351f',label='发布截止约 0.65 秒')],loc='lower center',bbox_to_anchor=(.5,-.31),frameon=False,ncol=2,fontsize=9)
fig.text(.5,.006,'草案路点按顺序用虚线连接。观察时段 19:46:23–19:46:37。',ha='center',fontsize=10)
fig.savefig(here/'slow_goal2_attempts.png',dpi=160,bbox_inches='tight',facecolor='white')

"""Generate the two-panel figure from measured endpoints, map snapshots and collision events."""
import csv,json,datetime
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib import font_manager
root=Path(__file__).resolve().parent
prop=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family']=prop.get_name()
plt.rcParams['axes.unicode_minus']=False
plt.rcParams['font.size']=10.5
hits=[r for r in csv.DictReader((root/'hit_endpoints.csv').open()) if r['topic']=='/velodyne_points']
m=np.genfromtxt(root/'field_at_cells.csv',names=True,delimiter=',')
stop=json.loads((root/'slow_collisions.json').read_text());counts=json.loads((root/'scan_counts.json').read_text())
base=datetime.datetime(2026,11,29,12,6,20).timestamp()
figure,(axes,tm)=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={'width_ratios':[.95,1.5]},constrained_layout=True)
axes.add_patch(Rectangle((-.13,-.055),.08,.11,facecolor='#758696',alpha=.20,edgecolor='#465b70',lw=1.4,label='旧安装区的水平范围'))
rs=np.array([[float(r['lidar_'+k]) for k in 'xyz'] for r in hits])
axes.plot(rs[:,0],rs[:,1],'.',ms=4.3,color='#d55325',alpha=.64,label='四个停车栅格的点')
axes.plot(0,0,marker='+',markersize=12,markeredgewidth=2,color='#182e43',label='扫描中心')
axes.set(xlim=(-.16,.16),ylim=(-.125,.15),aspect='equal',xlabel='向前（米）',ylabel='向左（米）',title='点在车头雷达的哪一侧？')
axes.axvline(0,lw=.6,color='#87939d',zorder=-1);axes.axhline(0,lw=.6,color='#87939d',zorder=-1)
axes.legend(frameon=False,loc='lower left',fontsize=9);axes.grid(alpha=.18)
for i in range(4):
 ts=np.array(sorted({float(r['source_time']) for r in hits if int(r['cell'])==i})); y=np.repeat(i,len(ts));tm.scatter(ts-base,y+.14,s=7,color='#127775',zorder=4)
 ok=m['cell_'+str(i)]==0; mt=m['fusion_time'][ok];tm.plot(mt-base,np.full(len(mt),i),'|',ms=7,color='#da7040')
import re
centers=np.array(counts['centers'])
for event in stop:
 idx=np.argmin(np.linalg.norm(centers-np.fromstring(re.search(r'voxel_center=\[([^\]]+)',event['msg'])[1],sep=' '),axis=1))
 tm.plot(event['t']-base,idx-.14,'v',color='#8b1c28',markersize=4.6)
tm.set(ylim=(3.48,-.46),xlim=(-1,53),yticks=range(4),yticklabels=['格 '+str(i+1) for i in range(4)],xlabel='距 12:06:20 的时间（秒）',title='回波、地图占用和停车日志逐拍对齐')
tm.grid(axis='x',alpha=.2)
tm.legend(handles=[Line2D([0],[0],marker='.',ls='',color='#127775',label='有扫描命中'),Line2D([0],[0],marker='|',ls='',color='#da7040',label='地图占用'),Line2D([0],[0],marker='v',ls='',color='#8b1c28',label='停车日志')],loc='upper center',bbox_to_anchor=(.5,-.15),ncol=3,frameon=False,fontsize=9)
figure.savefig(root/'near_lidar_evidence.png',dpi=180)

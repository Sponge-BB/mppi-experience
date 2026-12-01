#!/usr/bin/python3
"""Show the two saved geometric cross-sections of the frozen collision field."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'src/mm_remani/scripts/mppi'))
from active_arm_mppi import Snapshot
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('trial',type=Path);opt=ap.parse_args()
report=json.loads((opt.trial/'crossing_field_geometry.json').read_text())
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':10})
fig,axes=plt.subplots(1,2,figsize=(9.0,3.4),sharey=True,constrained_layout=True)
for ax,f in zip(axes,report['frames']):
    sn=Snapshot.decode(np.load(opt.trial/f['source']['file'])['wire'])
    h=sn.header
    centers=[h[8+i]+(np.arange(sn.distance.shape[i])+.5)*h[11] for i in range(3)]
    sl=np.min(sn.distance[np.abs(centers[0]-report['crossing_x_m'])<=.30],axis=0).T
    sy,sz=centers[1],centers[2]
    low=sl<=.5*h[11]
    points=np.where(low&(sz[:,None]>=.20)&(sz[:,None]<=1.6))
    ax.set_facecolor('#f2f5f6')
    ax.scatter(sy[points[1]],sz[points[0]],c='#144a63',s=10,marker='s',linewidths=0,label='地图近零距离格')
    ax.axvline(0,color='#ba502e',linestyle='--',lw=1.3,label='原路线中心')
    ax.set(xlim=(-1.85,1.85),ylim=(.15,1.65),xlabel='横向位置 y（m）',title='行人出现后 %.2f 秒'%f['source']['elapsed_since_actor_appearance_s'])
    ax.grid(alpha=.2)
axes[0].set_ylabel('离地高度 z（m）')
axes[1].legend(loc='upper left',fontsize=8)
fig.suptitle('横穿位置前后 30 厘米内，控制地图保留的障碍格')
fig.savefig(opt.trial/'crossing_field_section.png',dpi=155)

"""Render the two recorded standstills directly from the core bag on the Noetic host."""
from pathlib import Path
from datetime import datetime, timedelta, timezone
from bisect import bisect_left
import json
import rosbag
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,MultipleLocator

dest=Path(__file__).resolve().parent
root=dest.parent.parent
font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if hasattr(font_manager.fontManager, "addfont"):font_manager.fontManager.addfont(font.get_file())
plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':10})
tz=timezone(timedelta(hours=8))
def sec(s):return datetime.fromisoformat('2026-11-26T'+s+'+08:00').timestamp()
specs=[
 ('第 2 个目标　机器人开始左绕，随后参考路线进度冻结','19:46:20','19:46:44','19:46:24.123','19:46:35.484','参考进度冻结',1199),
 ('第 5 个目标　旧路线撤销，零速等待恢复路线','19:47:34','19:47:54','19:47:38.112','19:47:49.257','慢层限速为零',2384)]
keys=['/my_car_vel','/cmd_vel','/mm_controller_node/trajectory_progress','/planning/safety_speed_limit','/dynamic_points']
table={k:[] for k in keys}
for f in sorted(root.glob('core_*.bag')):
 with rosbag.Bag(str(f)) as bag:
  for n,m,t in bag.read_messages(keys):
   if n in keys[:2]:v=m.linear.x
   elif n==keys[2]:v=(m.vector.x,m.vector.z)
   elif n==keys[3]:v=m.data
   else:
    i=next(x for x in m.fields if x.name=='track_id')
    kind={3:'i2',4:'u2',5:'i4',6:'u4',7:'f4',8:'f8'}[i.datatype]
    ids=np.ndarray((m.width,),dtype=('>' if m.is_bigendian else '<')+kind,buffer=m.data,offset=i.offset,strides=(m.point_step,)) if m.width else []
    v={int(k):int(np.sum(ids==k)) for k in np.unique(ids)}
   table[n].append((t.to_sec(),v))
fig,axes=plt.subplots(3,2,figsize=(13.8,7.4),gridspec_kw={'height_ratios':[1.6,1.,1.]})
for j,(title,start,end,begin,finish,description,track_id) in enumerate(specs):
 a,b=sec(start),sec(end)
 for ax in axes[:,j]:
  ax.axvspan(sec(begin)-a,sec(finish)-a,color='#e9e5dc')
  ax.set_xlim(0,b-a);ax.grid(axis='y',alpha=.24);ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
 for k,color,label in [(keys[0],'#154d6b','底盘实测'),(keys[1],'#d17a24','MPPI 下发')]:
  arr=[(t-a,v) for t,v in table[k] if a<=t<=b];x,y=zip(*arr)
  axes[0,j].plot(x,y,lw=1.5 if k==keys[0] else 1.2,color=color,label=label,alpha=.95)
 x,y=[],[]
 for t,v in table[keys[3]]:
  if t<=a:x,y=[0],[v]
  if a<t<=b:x.append(t-a);y.append(v)
 if x:
  x.append(b-a);y.append(y[-1]);axes[0,j].step(x,[z if z>=0 else np.nan for z in y],where='post',color='#8b4f82',ls='--',lw=1.7,label='慢层限速上限')
 axes[0,j].set_ylim(-.14,.34);axes[0,j].set_ylabel('前进速度（米/秒）')
 axes[0,j].set_title(title,loc='left',weight='bold',fontsize=12,pad=10)
 axes[0,j].text((sec(begin)+sec(finish))/2-a,.306,description,ha='center',color='#554e43',fontsize=10)
 pr=[(t-a,v) for t,v in table[keys[2]] if a<=t<=b];xx=[q[0] for q in pr]
 axes[1,j].plot(xx,[q[1][1] if q[1][0]>0 else np.nan for q in pr],color='#235762',lw=1.65,label='有路线时的进度倍率')
 axes[1,j].plot(xx,[-.14 if v[0]==0 else np.nan for _,v in pr],color='#b44c38',lw=2.8,zorder=5,label='当前无执行路线')
 axes[1,j].set_ylim(-.25,1.15);axes[1,j].set_yticks([0,.5,1]);axes[1,j].set_ylabel('路线进度倍率')
 pp=[(t-a,v.get(track_id,0)) for t,v in table[keys[4]] if a<=t<=b];xx,yy=zip(*pp)
 axes[2,j].plot(xx,yy,lw=1.4,color='#388066')
 axes[2,j].set_ylim(bottom=-3);axes[2,j].set_ylabel('该目标的跟踪点数')
 axes[2,j].set_xlabel('录包本地时间');axes[2,j].xaxis.set_major_locator(MultipleLocator(4))
 axes[2,j].xaxis.set_major_formatter(FuncFormatter(lambda x,pos,a=a:datetime.fromtimestamp(a+x,tz).strftime('%H:%M:%S')))
 for ax in axes[:2,j]:ax.tick_params(axis='x',labelbottom=False)
axes[0,0].legend(loc='lower right',ncol=3,fontsize=8,frameon=False)
axes[1,1].legend(loc='upper right',fontsize=8,frameon=False)
fig.suptitle('两次停车时，障碍观测、控制指令与底盘反馈发生了什么',x=.065,ha='left',fontsize=17,weight='bold')
fig.text(.065,.025,'线速度小于零表示倒车。进度倍率为零表示参考时钟暂停，红色表示没有可执行路线。下图为同一跟踪编号的回波点数，人的位置没有人工标注。',fontsize=9,color='#45545b')
fig.subplots_adjust(left=.072,right=.967,bottom=.13,top=.87,hspace=.22,wspace=.2)
fig.savefig(dest/'motion_timeline.png',dpi=150,bbox_inches='tight',pad_inches=.25)

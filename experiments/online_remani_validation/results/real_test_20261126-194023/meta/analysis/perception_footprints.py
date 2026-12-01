"""Measured world-frame obstacle points versus the recorded route, for the two stop windows."""
from pathlib import Path
from datetime import datetime
import json,sys
import rosbag, yaml, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull
OUT=Path(__file__).resolve().parent;DATA=OUT.parent.parent
WS=next(p for p in DATA.parents if (p/'devel/setup.bash').exists())
sys.path.insert(0,str(WS/'src/mm_remani/scripts/mppi'))
from native_reference import NativeReference
def tm(sec):return datetime.fromisoformat('2026-11-26T'+sec+'+08:00').timestamp()
scenes=[('第二个目标','19:46:29.000','19:46:35.200',1199),('第五个目标','19:47:42.000','19:47:49.300',2384)]
mark={name:[tm(when),tm(after)] for name,when,after,k in scenes}
routes=[]; od=[]; cloud=[];nr=NativeReference()
for p in sorted(DATA.glob('core*.bag')):
 with rosbag.Bag(str(p)) as b:
  for n,m,t in b.read_messages(['/dynamic_points','/planning/trajectory','/odom']):
   k=t.to_sec()
   if n=='/planning/trajectory':
    if nr.feed(m,k) in ('replace','append'):routes.append((k,np.vstack(nr.refs)[:,:2].copy()))
   elif n=='/odom':
    v=m.pose.pose;od.append((k,np.array([v.position.x,v.position.y]),2*np.arctan2(v.orientation.z,v.orientation.w)))
   elif m.width:
    names=[f.name for f in m.fields];types={5:'<i4',6:'<u4',7:'<f4'}
    pts=np.frombuffer(m.data,dtype=dict(names=names,formats=[types[f.datatype] for f in m.fields],offsets=[f.offset for f in m.fields],itemsize=m.point_step))
    cloud.append((k,pts))
fixed=np.array(yaml.safe_load((DATA/'meta/vehicle-feedback-params.yaml').read_text())['remani_planner_node']['mm']['fixed_collision_spheres'])
ang=np.linspace(0,2*np.pi,61);outline=np.column_stack((np.cos(ang),np.sin(ang)));surface=(fixed[:,None,:2]+fixed[:,None,3:4]*outline).reshape(-1,2);outline=surface[ConvexHull(surface).vertices]
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':12})
fig,axs=plt.subplots(1,2,figsize=(10,6.0));metadata=json.loads((OUT/'perception_evidence.json').read_text())
for ax,(name,when,after,ob) in zip(axs,scenes):
 t,t2=mark[name];route=[r for rt,r in routes if rt<=t][-1];_,xy,yaw=min(od,key=lambda r:abs(r[0]-t));c,s=np.cos(yaw),np.sin(yaw);hull=xy+outline@np.array([[c,s],[-s,c]])
 ax.fill(*hull.T,color='#585c66',alpha=.8,zorder=4);ax.plot(*xy,'o',ms=4,c='white',zorder=5)
 ax.plot(*route.T,color='#225a83',ls='-' if ob==1199 else '--',lw=2.1,zorder=2)
 vv=[];pointtimes=[]
 for tt,color in [(t,'#bd3a1d'),(t2,'#3c8372')]:
  tc,p=min((x for x in cloud if ob in x[1]['track_id']),key=lambda r:abs(r[0]-tt));assert abs(tc-tt)<.1
  p=p[p['track_id']==ob];xyc=np.stack([p['x'],p['y']],axis=-1);ax.scatter(*xyc.T,s=17,alpha=.72,c=color,zorder=4,edgecolors='none')
  pointtimes.append(datetime.fromtimestamp(tc).strftime('%H:%M:%S.%f')[:-3]); vv.append(xyc.mean(axis=0))
 for z,offs,label,c0 in zip(vv,[(12,14),(10,-30)] if ob==1199 else [(12,12),(-2,-32)],pointtimes,['#9d341b','#266452']):
  ax.annotate(label,(z[0],z[1]),xytext=offs,textcoords='offset points',fontsize=9,color=c0)
 ax.set_title(name+'　'+when[:8]+' 停车位置',loc='left',fontsize=13)
 ax.set(xlim=(-1.35,1.55),ylim=(-1.75,1.55),aspect='equal',xlabel='世界坐标 X（米）');ax.set_ylabel('世界坐标 Y（米）')
 ax.grid(alpha=.15)
stats=['静止簇最近点距在用路线中心 0.3 厘米','静止簇最近点距已撤路线中心 37.4 厘米']
for ax,note in zip(axs,stats):ax.text(.02,.025,note,transform=ax.transAxes,fontsize=10,va='bottom',color='#2f3540',bbox=dict(boxstyle='round,pad=.3',fc='white',ec='#d8dade',alpha=.93))
fig.suptitle('站住和移开时，跟踪器实际看到了什么',x=.075,ha='left',y=.97,fontsize=18,weight='bold')
fig.legend([Line2D([],[],c='#225a83'),Line2D([],[],c='#225a83',ls='--'),Line2D([],[],c='#585c66',marker='s',ls=''),Line2D([],[],c='#bd3a1d',marker='o',ls=''),Line2D([],[],c='#3c8372',marker='o',ls='')],['在用路线','撤销前路线','停车时固定车身轮廓','静止时实测点','移开后实测点'],loc='upper center',bbox_to_anchor=(.5,.91),ncol=5,frameon=False,fontsize=10)
fig.text(.075,.021,'点为同一跟踪编号的实测表面在地面的投影。车身由实车碰撞球俯视外轮廓绘制。每幅蓝线采用停车时刻最新已有的整条路线。',fontsize=9)
fig.subplots_adjust(wspace=.24,left=.08,right=.98,top=.77,bottom=.12)
fig.savefig(OUT/'perception_footprints.png',dpi=155,bbox_inches='tight')

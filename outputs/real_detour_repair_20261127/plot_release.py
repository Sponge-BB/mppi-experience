"""Plot the measured robot paths in the two repeated standing-person scenes."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np

out = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--prefix', default='release')
parser.add_argument('--trials',type=Path)
args = parser.parse_args()
trial_dirs = json.loads(args.trials.read_text()) if args.trials else {}
plt.rcParams['font.family'] = font_manager.FontProperties(
    fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, sharey=True)
for column, scene in enumerate(('center', 'side')):
    for row in range(2):
        ax = axes[row, column]
        case = '%s_%d' % (scene,row+1)
        trial = out / trial_dirs.get(case,args.prefix+'_'+case)
        state = np.genfromtxt(trial/'state.csv', delimiter=',', names=True)
        summary = json.loads((trial/'checked_summary.json').read_text())
        with (trial/'obstacles.csv').open() as f:
            actor = list(csv.DictReader(f))[-1]
        x, y, w, h = (float(actor[k]) for k in ('x','y','size_x','size_y'))
        ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,fc='#f1be70',ec='#ac651c',
                               label='行人停下后占据的位置'))
        ax.plot(state['x'],state['y'],color='#275f80',lw=2.2,label='底盘中心的实际轨迹')
        change = summary.get('first_new_route_after_stop_at_s')
        if change is not None:
            idx = np.argmin(np.abs(state['t']-change))
            ax.plot(state['x'][idx],state['y'][idx],'o',mfc='white',mec='#275f80',
                    label='人停下后慢层首次发新路线')
        ax.plot(3,0,'*',ms=10,color='#90435d',label='目标')
        ax.set_title(('中央停人' if scene=='center' else '路旁停人')+' · 第%d次'%(row+1))
        ax.set_aspect('equal',adjustable='box')
        ax.grid(alpha=.18)
        if row==1: ax.set_xlabel('前进方向（米）')
        if column==0: ax.set_ylabel('横向位置（米）')
handles, labels = axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False)
fig.tight_layout(rect=[0,.09,1,1])
fig.savefig(out/'实测仿真行驶轨迹.png',dpi=160,bbox_inches='tight')

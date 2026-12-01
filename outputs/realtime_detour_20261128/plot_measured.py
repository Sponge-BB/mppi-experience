"""Plot measured numerical base trajectories and issued steering timestamps."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import numpy as np


def columns(path):
    with path.open() as stream:
        return {name: np.array(values) for name, values in read_values(stream).items()}


def read_values(stream):
    reader = csv.DictReader(stream)
    result = {key: [] for key in reader.fieldnames}
    for row in reader:
        for key in result:
            result[key].append(float(row[key]))
    return result


def draw(axis, folder, title):
    state = columns(folder / 'state.csv')
    person = columns(folder / 'obstacles.csv')
    result = json.loads((folder / 'result.json').read_text())
    stationary = np.flatnonzero(person['vy'] == 0.)
    first = stationary[0]
    reverse = np.flatnonzero(person['vy'] < 0.)
    end = person['t'][reverse[0]] if len(reverse) else np.inf
    begin = person['t'][first]
    axis.plot(state['x'], state['y'], color='#146b81', linewidth=2.6, label='底盘实测轨迹')
    held = (state['t'] >= begin) & (state['t'] <= end)
    axis.plot(state['x'][held], state['y'][held], color='#cc582e', linewidth=3.4, label='人停在中线时')
    x, y, dx, dy = [person[field][first] for field in ('x','y','size_x','size_y')]
    axis.add_patch(Rectangle((x-dx/2, y-dy/2), dx, dy, facecolor='#55424a', alpha=.68, label='停住的人'))
    axis.plot([x,x], [person['y'][0],y-dy/2], linestyle=':', linewidth=1.3, color='#75626c')
    axis.plot(3.,0., marker='*', color='#197249',markersize=12,label='目标')
    axis.plot(state['x'][-1],state['y'][-1], 'o', color='#146b81',markersize=4)
    axis.set_title(title,fontsize=12)
    axis.set(xlim=(-.15,3.25),ylim=(-1.85,1.55),aspect='equal',xlabel='前进方向（米）')
    axis.grid(alpha=.18)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('crossing')
    parser.add_argument('standing')
    parser.add_argument('repeat_standing')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    plt.rcParams['font.family'] = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(2,2,figsize=(8.2,8.3),sharey=True)
    for ax,name,title in zip(axes.flat, ['reversal_before',args.crossing,args.standing,args.repeat_standing],
                             ['改前 · 横穿、站定、折返','改后 · 横穿、站定、折返',
                              '改后 · 持续站定，第 1 次','改后 · 持续站定，第 2 次']):
        draw(ax,root/name,title)
    for ax in axes[:, 0]:
        ax.set_ylabel('横向位置（米）')
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False)
    fig.subplots_adjust(bottom=.10,left=.09,right=.985,top=.95,wspace=.12,hspace=.30)
    fig.savefig(root/'闭环轨迹.png',dpi=160,bbox_inches='tight')

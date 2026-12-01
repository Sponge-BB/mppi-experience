#!/usr/bin/python3
"""Draw recorded map and polynomial route keyframes on one trial clock."""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image
import rosbag

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src/mm_remani/scripts'))
from mppi.active_arm_mppi import Snapshot
from mppi.native_reference import NativeReference

ROUTE = '/planning/trajectory'
PROGRESS = '/mm_controller_node/trajectory_progress'
STATUS = '/sim/scene_status'


def read_records(trial):
    geometry, received, accepted, actors = {}, [], [], []
    ref = NativeReference()
    last_stamp = None
    with rosbag.Bag(str(trial / 'planning.bag')) as bag:
        for topic, msg, t in bag.read_messages(topics=[ROUTE, PROGRESS, STATUS]):
            ns = t.to_nsec()
            if topic == ROUTE:
                action = ref.feed(msg, t.to_sec())
                if action != 'replace':
                    raise ValueError(f'Unexpected route action in comparison trial: {action}')
                key = msg.header.stamp.to_nsec()
                received.append((ns, key))
                geometry[key] = np.vstack(ref.refs)[:, :2]
            elif topic == PROGRESS:
                key = round(msg.vector.x * 1e9)
                if key != last_stamp:
                    last_stamp = key
                    accepted.append((ns, key))
            else:
                actors.append((ns, json.loads(msg.data)['actor'] is not None))
    if len(received) != 2 or len(accepted) != 3:
        raise ValueError('Expected two native routes and their consumer confirmations')
    for rx, stamp in received:
        if not any(key == stamp and t >= rx for t, key in accepted):
            raise ValueError('Recorded controller did not confirm a received route')
    return geometry, received, accepted, actors


def read_csv(path):
    with path.open() as stream:
        return np.array([[float(row[k]) for k in ('t', 'x', 'y')] for row in csv.DictReader(stream)])


def section(path, crossing_x):
    with np.load(path) as record:
        snap = Snapshot.decode(record['wire'])
    h = snap.header
    centers = [h[8+i] + (np.arange(snap.distance.shape[i])+.5)*h[11] for i in range(3)]
    distance = np.min(snap.distance[np.abs(centers[0]-crossing_x) <= .30], axis=0).T
    iy, ix = np.where((distance <= .5*h[11]) & (centers[2][:, None] >= .2)
                      & (centers[2][:, None] <= 1.6))
    return centers[1][ix], centers[2][iy]


def render(trial):
    geometry, routes, controls, actor_present = read_records(trial)
    capture = json.loads((trial/'crossing_field_capture.json').read_text())
    start = 1000. + json.loads((trial/'result.json').read_text())['start_time_s']
    sec = lambda ns: ns/1e9 - start
    snapshots = capture['records']
    crossing_x = json.loads((trial/'obstacle_appearance.json').read_text())['placement']['fixed_world_x_m']
    maps = [section(trial/f['file'], crossing_x) for f in snapshots]
    plant = read_csv(trial/'state.csv')
    people = read_csv(trial/'obstacles.csv')
    received2, new = routes[1]
    accepted2 = next(t for t, key in controls if key == new)
    frames = [(round(snapshots[0]['receipt']*1e9), '第一张地图到达'),
              (received2, '录包收到绕行路线'),
              (accepted2, '控制器确认采用绕行路线'),
              (round(snapshots[1]['receipt']*1e9), '第二张地图到达，行人已离场')]
    assert frames == sorted(frames)
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':10})
    blue, orange, green, violet, red = '#1c59b3','#cc6b09','#157c64','#7d4097','#ab4836'
    imgs, details = [], []
    for number, (now, heading) in enumerate(frames, 1):
        t = sec(now)
        mi = max(i for i, f in enumerate(snapshots) if round(f['receipt']*1e9) <= now)
        source = snapshots[mi]
        confirmed = [key for when, key in controls if when <= now][-1]
        published = [key for when, key in routes if when <= now][-1]
        waiting = published != confirmed
        prior_actor = [active for when, active in actor_present if when <= now][-1]
        person = people[people[:, 0] <= t+1.e-9]
        base = plant[plant[:, 0] <= t+1.e-9]
        fig, (ax, side) = plt.subplots(1, 2, figsize=(11.9, 5.5), dpi=120)
        fig.subplots_adjust(left=.065, right=.98, bottom=.25, top=.73, wspace=.20)
        fig.text(.06,.94, '横穿留下的地图痕迹与机器人换路',fontsize=19,weight='bold',color='#182b3b')
        fig.text(.06,.865, f'{number} / 4     {t:.3f} s    {heading}',fontsize=14,color='#283e4c',weight='bold')
        for axis in (ax, side):
            axis.set_facecolor('#f2f5f7')
            axis.grid(alpha=.2)
            axis.set_xlim(-2.65,3.65)
            axis.set_xlabel('横向位置 y（米）')
        ax.set(title='俯视：行人横穿与机器人路线',ylabel='前进方向 x（米）',ylim=(-.26,3.4))
        ax.set_aspect('equal',adjustable='box')
        ax.axhspan(crossing_x-.30,crossing_x+.30,color='#8299aa',alpha=.15)
        ax.plot(person[:,2],person[:,1],color=violet,lw=2.0,ls=':')
        if prior_actor:
            ax.scatter(person[-1,2],person[-1,1],color=violet,s=42,marker='o',zorder=6)
        else:
            ax.scatter(person[-1,2],person[-1,1],color=violet,s=50,marker='x',zorder=6)
        ax.plot(*geometry[confirmed][:,::-1].T,color=blue,lw=3.,zorder=3)
        if waiting:
            ax.plot(*geometry[published][:,::-1].T,color=orange,lw=2.7,ls='--',zorder=4)
        ax.plot(base[:,2],base[:,1],color=green,lw=1.8,zorder=5)
        ax.scatter(base[-1,2],base[-1,1],color=green,edgecolor='white',s=62,zorder=7)
        ax.plot(0,3.,marker='*',ms=10,color='#283e4c',zorder=7)
        side.set(title=f'地图剖面：第 {mi+1} 张，融合于 {source["fusion"]-start:.3f} s',
                 ylabel='离地高度 z（米）',ylim=(.12,1.68))
        side.scatter(*maps[mi],color='#25516a',s=11,marker='s',linewidths=0)
        side.axvline(0,color=red,ls='--',lw=1.7)
        state = '本帧刚收到地图' if round(source['receipt']*1.e9) == now else '此刻没有新快照，继续显示上次采样'
        side.text(.99,.96,state,transform=side.transAxes,va='top',ha='right',fontsize=9,
                  bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=3))
        show = [Line2D([],[],color=blue,lw=3,label='控制器已确认的路线'),
                Line2D([],[],color=orange,ls='--',lw=2.5,label='已收到、待确认的路线'),
                Line2D([],[],color=green,marker='o',lw=2,label='底盘实走轨迹与当前位置'),
                Line2D([],[],color=violet,ls=':',marker='o' if prior_actor else 'x',lw=2,
                       label='行人轨迹与当前位置' if prior_actor else '行人轨迹与最后位置'),
                Line2D([],[],marker='*',color='#283e4c',ls='',ms=10,label='机器人目标'),
                Line2D([],[],marker='s',color='#25516a',ls='',label='地图近零距离格'),
                Line2D([],[],color=red,ls='--',label='原直线的横向位置')]
        fig.legend(handles=show,loc='lower center',bbox_to_anchor=(.5,.065),ncol=4,frameon=False,
                   fontsize=9,columnspacing=1.6,handlelength=2.0)
        fig.text(.5,.025,'时间从本轮试验开始计。浅灰带是取样范围：横穿位置前后各 30 厘米。深色格来自控制距离场（距离 ≤ 2.5 厘米）。',
                 ha='center',fontsize=9,color='#42515c')
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert('RGB'))
        plt.close(fig)
        details.append({'frame':number,'title':heading,'trial_seconds':round(t,6),'bag_or_capture_ros_s':now/1e9,
                        'map_file':source['file'],'map_fusion_ros_s':source['fusion'],'map_received_ros_s':source['receipt'],
                        'latest_received_route_stamp_ns':published,'controller_confirmed_route_stamp_ns':confirmed,
                        'actor_present_last_scene_status':prior_actor})
    dest = trial/'crossing_map_and_route.gif'
    imgs[0].save(dest,save_all=True,append_images=imgs[1:],duration=[2100,2400,2200,3000],loop=0,disposal=2)
    dest.with_suffix('.json').write_text(json.dumps({'time_origin_ros_s':start,'route_topic':ROUTE,
        'controller_topic':PROGRESS,'scene_topic':STATUS,'frames':details},indent=2,ensure_ascii=False)+'\n')
    print(dest)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    render(parser.parse_args().trial)

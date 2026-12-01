#!/usr/bin/python3
"""Render each three-way comparison using recorded plant states and obstacle truth."""
import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src/mm_remani/scripts'))
from mppi.active_arm_model import PiperArmModel

SCENES = {'arm_head_on': '迎面移动的高处障碍', 'multi_crossing': '多个移动障碍'}
GROUPS = {'native': 'REMANI', 'mppi_arm': 'REMANI + MPPI', 'mppi_frozen': 'MPPI + 冻结初始参考'}
COLORS = ['#f6f8fa', '#182e43', '#d8e3e8', '#5287a0', '#7541a6', '#df7842',
          '#478771', '#b84f76', '#97b5bd', '#973a3a', '#ffffff', '#428b7f']
BG, INK, GRID, BODY, ARM, OB1, OB2, OB3, TRACE, HIT, WHITE, GOAL = range(len(COLORS))
FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
FONTS = {n: ImageFont.truetype(FONT_PATH, n) for n in (12, 14, 17, 20)}
PALETTE = [int(color[i:i+2], 16) for color in COLORS for i in (1, 3, 5)]
PALETTE += [0] * (768-len(PALETTE))
W, H, COL = 1050, 510, 350


def load_trial(directory):
    info = json.loads((directory/'experiment.json').read_text())
    result = json.loads((directory/'result.json').read_text())
    events = [json.loads(line) for line in (directory/'control_events.jsonl').read_text().splitlines()]
    with (directory/'state.csv').open() as stream:
        records = list(csv.DictReader(stream))
    state = {key: np.array([float(r[key]) for r in records]) for key in records[0]}
    base = np.column_stack([state[k] for k in ('x', 'y', 'yaw')])
    joints = np.column_stack([state['joint%d' % i] for i in range(1, 7)])
    model = PiperArmModel.from_parameters(directory/'parameters.yaml')
    spheres = model.body_spheres_batch(joints, base)
    # Get the ROS /clock offset from the scene message itself.
    origin = next(e['ros_time'] - e['data']['sim_time_s'] for e in events if e['kind'] == 'scene')
    goal_stamp = next(e['ros_time'] for e in events if e['kind'] == 'auto_goal')
    zero = goal_stamp - origin - result['start_time_s']
    time = state['t'] - zero
    hits = result.get('first_violation') or {}
    goal_events = [e['data']['sim_time_s']+origin-goal_stamp for e in events
                   if e['kind'] == 'scene' and e['data'].get('goal_reached')]
    arrival = min(goal_events, default=None)
    end = hits['t'] - zero if hits else arrival if arrival is not None else time[-1]
    ids, obstacles = set(), defaultdict(list)
    with (directory/'obstacles.csv').open() as stream:
        for row in csv.DictReader(stream):
            actor_id = int(row['id'])
            ids.add(actor_id)
            index = int(np.searchsorted(state['t'], float(row['t'])))
            if index >= len(time) or abs(state['t'][index] - float(row['t'])) > 1e-6:
                raise ValueError(f"obstacle and plant recording times differ in {directory}")
            pose = tuple(float(row[k]) for k in ('x', 'y', 'z', 'size_x', 'size_y', 'size_z'))
            obstacles[index].append((actor_id, pose))
    appearance = result.get('appearance_time_s')
    appearance = appearance+origin-goal_stamp if appearance is not None else None
    clip = (time >= 0) & (time <= end+.001)
    after = clip & (time >= (appearance if appearance is not None else np.inf))
    response = [e for e in events if appearance is not None and appearance <= e['ros_time']-goal_stamp <= end]
    event_rows = [e['data'] for e in response if e['kind'] == 'mppi_status']
    status = Counter(e.get('state', 'unknown') for e in event_rows)
    chosen = Counter('/'.join(e['selected_family']) if isinstance(e.get('selected_family'), list)
                     else str(e.get('selected_family') or e.get('mode') or 'unspecified') for e in event_rows
                     if e.get('state') == 'command_delivered')
    executed = [e for e in events if e['kind'] == 'execution_reference' and e['data']['action'] == 1]
    slow_adds = {}
    for e in executed:
        slow_adds.setdefault(e['data']['stamp_ns'], round(e['ros_time']-goal_stamp, 3))
    gate = Counter(e['data']['policy'] for e in events if e['kind'] == 'reference_gate')
    if hits:
        outcome = '碰撞' if result['collision_physical'] else '约束失败'
    elif result['goal_reached']:
        outcome = '到达'
    else:
        outcome = '未到达'
    stats = dict(scene=info['scene'], group=info['group'], outcome=outcome,
                 terminal_reason=result['reason'], actors=sorted(ids),
                 goal_reached=result['goal_reached'], physical_collision=result['collision_physical'],
                 obstacle_after_goal_s=appearance, reached_after_goal_s=arrival,
                 first_violation=hits or None, end_after_goal_s=float(end),
                 base_path_m=result['base_path_length_m'], max_abs_lateral_m=float(np.max(np.abs(base[clip, 1]))),
                 max_joint_change_after_appearance_deg=None, goal_error_m=result['goal_position_error_m'],
                 min_base_actor_gap_m=result['min_base_box_gap_m'], min_arm_actor_gap_m=result['min_arm_box_gap_m'],
                 executed_plan_first_block_times_after_goal_s=list(slow_adds.values()),
                 reference_gate_recorded_blocks=dict(gate),
                 sampled_post_appearance_mppi_status=dict(status), sampled_post_appearance_selections=dict(chosen))
    stats['first_observed_arm_only_after_obstacle_s'] = next((
        e['ros_time']-goal_stamp-appearance for e in response if e['kind']=='mppi_status'
        and e['data'].get('mode')=='arm_only' and e['data'].get('state')=='command_delivered'), None)
    stats['stop_actions_after_obstacle_s'] = [
        e['ros_time']-goal_stamp-appearance for e in response
        if e['kind']=='execution_reference' and e['data']['action'] in (2, 5)]
    if after.any():
        anchor = max(0, np.searchsorted(time, appearance, side='right')-1)
        stats['max_joint_change_after_appearance_deg'] = float(np.rad2deg(abs(joints[after]-joints[anchor])).max())
    contact = None
    if hits and 'state' in hits:
        z = np.asarray(hits['state'])
        boxes = hits.get('actor') or []
        if isinstance(boxes, dict):
            boxes = [boxes]
        contact = (model.body_spheres(z[5:11], z[:3]),
                   [(box['id'], box['center']+box['size']) for box in boxes])
    goal = (float(info['goal_x']), 0.)
    return dict(stats=stats, obstacles=obstacles, base=base, q=joints, spheres=spheres,
                split=len(model.fixed_spheres), time=time, end=end, goal=goal, contact=contact)


def label(draw, xy, text, size=14, color=INK):
    draw.text(xy, text, font=FONTS[size], fill=color, stroke_width=0)


def limits(trials):
    xs, ys, zs = [-.55, 3.5], [-.85, .85], [0., 1.5]
    for tr in trials:
        stop = np.searchsorted(tr['time'], tr['end'], side='right')
        s = tr['spheres'][:max(1, stop), :, :]
        for a, vals in enumerate((xs, ys, zs)):
            vals.extend([(s[:, :, a] - s[:, :, 3]).min(), (s[:, :, a] + s[:, :, 3]).max()])
        for index, actors in tr['obstacles'].items():
            if index < stop:
                for _, pose in actors:
                    for a, vals in enumerate((xs, ys, zs)):
                        vals.extend([pose[a]-.5*pose[a+3], pose[a]+.5*pose[a+3]])
    return [(min(vals)-.08, max(vals)+.08) for vals in (xs, ys, zs)]


def projection(col, top, ranges):
    x0, x1 = ranges[0]
    a = 1 if top else 2
    y0, y1 = ranges[a]
    ymid, panel_height = (181, 171) if top else (365, 137)
    scale = min((COL-32)/(x1-x0), panel_height/(y1-y0))
    def point(x, y):
        return (round(col*COL+COL/2+(x-(x0+x1)/2)*scale), round(ymid-(y-(y0+y1)/2)*scale))
    return a, scale, point


def background(scene, ranges):
    image = Image.new('P', (W, H), BG)
    image.putpalette(PALETTE)
    d = ImageDraw.Draw(image)
    label(d, (16, 4), SCENES[scene]+'  ·  三组闭环仿真', 20)
    label(d, (17, 36), '俯视 XY  /  侧视 XZ     网格 0.5 m     蓝灰为底盘、紫色为机械臂、彩色方框为障碍物、绿十字为导航目标', 14)
    for c, name in enumerate(GROUPS.values()):
        label(d, (c*COL+15, 61), name, 17)
        if c:
            d.line((c*COL, 60, c*COL, H-42), fill=GRID)
        for top in (True, False):
            a, _, to = projection(c, top, ranges)
            xl, xh = ranges[0]
            yl, yh = ranges[a]
            for x in np.arange(math.ceil(xl*2), math.floor(xh*2)+1)*.5:
                d.line((to(x, yl), to(x, yh)), fill=GRID)
            for y in np.arange(math.ceil(yl*2), math.floor(yh*2)+1)*.5:
                d.line((to(xl, y), to(xh, y)), fill=GRID if y else TRACE)
            label(d, (c*COL+10, 87 if top else 285), 'XY' if top else 'XZ', 12)
    label(d, (14, H-32), '按各组目标发布时刻对齐  ·  根据记录的关节、底盘及障碍物真值重绘  ·  结束的组保持末帧', 14)
    return image


def render(scene, trials, output):
    ranges = limits(trials)
    bg = background(scene, ranges)
    frames = []
    for t in np.arange(0, max(tr['end'] for tr in trials)+.45, .4):
        frame = bg.copy()
        d = ImageDraw.Draw(frame)
        label(d, (W-140, 9), 't = %.1f s' % t, 17)
        for c, tr in enumerate(trials):
            index = min(len(tr['time'])-1, max(0, np.searchsorted(tr['time'], min(t, tr['end']), side='right')-1))
            spheres, actors = tr['spheres'][index], tr['obstacles'].get(index, [])
            if t >= tr['end'] and tr['contact']:
                spheres, actors = tr['contact']
            for top in (True, False):
                a, scale, to = projection(c, top, ranges)
                for actor_id, p in actors:
                    color = (OB1, OB2, OB3)[(actor_id-1)%3]
                    d.rectangle((to(p[0]-p[3]/2, p[a]+p[a+3]/2), to(p[0]+p[3]/2, p[a]-p[a+3]/2)),
                                outline=color, width=3)
                if top:
                    gx, gy = to(*tr['goal'])
                    d.line((gx-4, gy, gx+4, gy), fill=GOAL, width=2)
                    d.line((gx, gy-4, gx, gy+4), fill=GOAL, width=2)
                    path = [to(x, y) for x, y in tr['base'][:index+1:3, :2]]
                    if len(path)>1:
                        d.line(path, fill=TRACE, width=2)
                for k, s in enumerate(spheres):
                    x, y = to(s[0], s[a])
                    r = max(2, round(s[3]*scale))
                    d.ellipse((x-r, y-r, x+r, y+r), fill=BODY if k < tr['split'] else ARM)
            st = tr['stats']
            if t >= tr['end']-.00001:
                value = st['outcome']
            elif st['obstacle_after_goal_s'] is None or t < st['obstacle_after_goal_s']:
                value = '障碍出现前'
            else:
                value = '运动记录'
            label(d, (c*COL+15, 448), value, 17, HIT if value in ('碰撞','约束失败','未到达') else INK)
        frames.append(frame)
    frames[-1].save(output.with_suffix('.png'))
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=[110]*(len(frames)-1)+[1250], loop=0,
                   optimize=False, disposal=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', type=Path)
    args = parser.parse_args()
    out = args.suite/'report'
    out.mkdir(exist_ok=True)
    metrics = {}
    for scene in SCENES:
        trials = [load_trial(args.suite/scene/group) for group in GROUPS]
        for group, tr in zip(GROUPS, trials):
            if (tr['stats']['scene'], tr['stats']['group']) != (scene, group):
                raise ValueError('trial manifest does not match '+str(args.suite/scene/group))
        render(scene, trials, out/(scene+'.gif'))
        metrics[scene] = [tr['stats'] for tr in trials]
    (out/'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()

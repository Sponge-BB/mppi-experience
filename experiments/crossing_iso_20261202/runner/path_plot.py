#!/usr/bin/python3
"""Export measured base poses from completed isolated simulations and plot across repetitions."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read_trace(path):
    return np.genfromtxt(path / 'state.csv', delimiter=',', names=True)


def write_tables(runs, folder):
    with (folder / 'sampled_paths.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['trial', 'time_s', 'x_m', 'y_m', 'yaw_deg'])
        for path in runs:
            state = read_trace(path)
            indices = np.unique(np.r_[np.arange(0, len(state), 5), len(state)-1])
            for row in state[indices]:
                writer.writerow([path.name, round(float(row['t']), 3), round(float(row['x']), 4),
                                 round(float(row['y']), 4), round(float(np.degrees(row['yaw'])), 2)])


def draw(panels, dest):
    plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'],
                         'axes.unicode_minus': False, 'font.size': 10})
    fig = plt.figure(figsize=(9, 6.3), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])]
    seen = set()
    shades = ['#536474', '#087860', '#b45a28']
    for ax, (label, paths) in zip(axes, panels):
        for i, path in enumerate(paths):
            state = read_trace(path)
            info = json.loads((path / 'experiment.json').read_text())
            legend = ['原版', '隔离候选 · 第一次', '隔离候选 · 重复'][i]
            ax.plot(state['x'], state['y'], color=shades[i], linewidth=2.1,
                    label=legend if legend not in seen else None, linestyle=['--', '-', ':'][i])
            seen.add(legend)
        ax.axhline(0., color='#9ca9b2', linewidth=.65, zorder=0)
        ax.scatter(0., 0., color='#263c53', s=28, zorder=4)
        goal = info['goal_x']
        ax.scatter(goal, 0., marker='*', color='#263c53', s=95, zorder=4)
        ax.set(xlabel='前进方向 x (m)', ylabel='横向 y (m)', title=label)
        ax.set_aspect('equal', 'box')
        ax.grid(alpha=.18)
        for edge in ('right', 'top'):
            ax.spines[edge].set_visible(False)
    fig.legend(loc='lower center', bbox_to_anchor=(.5, 1.015), ncol=3, frameon=False)
    fig.savefig(dest, dpi=135, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cross', nargs='+', type=Path, required=True)
    parser.add_argument('--mirror', nargs='+', type=Path, required=True)
    parser.add_argument('--combined', nargs='+', type=Path, required=True)
    parser.add_argument('--titles', nargs=3, default=['横穿', '镜像横穿', '先横穿、再迎面'])
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    complete = [p for p in sorted(args.run_root.iterdir()) if (p/'result.json').is_file()]
    for p in [args.cross[0],args.mirror[0],args.combined[0]]:
        if p not in complete:
            complete.append(p)
    write_tables(complete, args.output)
    draw(zip(args.titles, [args.cross, args.mirror, args.combined]), args.output/'measured_paths.png')

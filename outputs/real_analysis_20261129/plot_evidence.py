"""Draw three panels from recorded sensor/odometry data. Run stop/collect.py first."""
import csv
import json
import pickle
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

out = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False,
                     "font.size": 10, "figure.facecolor": "white", "axes.spines.top": False,
                     "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
blue, orange, green = "#166993", "#b54722", "#2e7665"
with (out/"cloud/device_hit_matches.csv").open() as f:
    hits = list(csv.DictReader(f))
ax = axes[0]
ax.add_patch(Rectangle((-5.5, -13), 11, 8, facecolor="#dae3e8", edgecolor="#576671"))
ax.text(0, -9.2, "雷达后上方过滤区", va="center", ha="center", fontsize=9)
ax.scatter([-100*float(h["raw_y"]) for h in hits], [100*float(h["raw_x"]) for h in hits],
           s=15, alpha=.45, c=orange, linewidths=0, label="引起停车的原始点")
ax.scatter([0], [0], marker="^", s=62, color=blue, label="雷达原点（朝前）")
ax.axhline(0, color="#999999", alpha=.4, linewidth=.8)
ax.set(xlim=(-16, 16), ylim=(-15, 17), aspect="equal", ylabel="向前距离（厘米）",
       xlabel="车左 ← 横向位置（厘米） → 车右", title="停车点出现在雷达左前方")
ax.legend(loc="upper right", fontsize=8, frameon=False)
ax = axes[1]
summary = json.loads((out/"side/summary.json").read_text())["4"]["one_second_windows"]
times = ["12:06:07.5","12:06:16.5","12:06:22.5"]
for key, label, color, delta in [("track_gap","正在跟踪的障碍",blue,-.18),
                                ("other_patch_gap","绕行侧另一片点云",orange,.18)]:
    values = [summary[t][key]*100 for t in times]
    bars = ax.bar(np.arange(3)+delta, values, .32, color=color, label=label)
    for b, value in zip(bars, values):
        ax.text(b.get_x()+b.get_width()/2, value+1.5, "%.0f"%value, ha="center", color=color)
ax.set(xticks=[0,1,2],xticklabels=["12:06:07–08","12:06:16–17","12:06:22–23"],
       ylim=(0,107), ylabel="底盘外缘至点云的距离（厘米）",title="第 4 个目标绕行时，两侧距离发生分化")
ax.tick_params(axis="x", labelsize=9)
ax.legend(loc="upper right", fontsize=9, frameon=False)
ax = axes[2]
source = pickle.load(open("/tmp/stop29.pkl","rb"))
speed_rows = []
for topic, label, color in [("/cmd_vel","发送的底盘指令",blue),("/my_car_vel","底盘反馈",green)]:
    samples = []
    for t, val in source[topic]:
        if 344.7 <= t <= 346.3:
            speed = val[0] if topic=="/cmd_vel" else float(re.search(r"linear:\s+x: ([^\n]+)",val).group(1))
            samples.append((t-345, speed))
            speed_rows.append([topic, t-345, speed])
    ax.step(*np.array(samples).T, where="post", color=color, lw=2, label=label)
with (out/"stop/speed_trace.csv").open("w") as f:
    wr=csv.writer(f)
    wr.writerow(["topic","seconds_after_120545","linear_m_s"])
    wr.writerows(sorted(speed_rows, key=lambda row: row[1]))
for moment, caption, height in [(.253,"确认动态障碍",.285),(.398,"快层发零速",.255),(1.047,"慢层限零",.285)]:
    ax.axvline(moment,color="#87665c",ls=":",lw=1)
    ax.text(moment, height, caption, ha="right" if moment==.253 else "left", fontsize=9)
ax.set(xlim=(-.28,1.3),ylim=(-.045,.315),xlabel="相对 12:05:45 的时间（秒）",
       ylabel="底盘前进速度（米/秒）",title="人突然出现时，先发零速的是快层")
ax.legend(loc="center right",frameon=False,fontsize=9)
for ax in axes:
    ax.grid(axis="y", lw=.5, alpha=.22)
    ax.set_axisbelow(True)
fig.savefig(out/"实车证据.png", dpi=160, bbox_inches="tight")

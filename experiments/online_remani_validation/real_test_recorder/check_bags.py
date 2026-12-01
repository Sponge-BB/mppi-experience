#!/usr/bin/env python3
"""录包收尾检查：只读 bag 索引，不解码消息。列出必需话题缺失、未正常关闭的分段。"""
import collections
import glob
import os
import sys

import rosbag

# 分析本次问题必须拿到的话题：缺任何一个都要现场补录
REQUIRED = [
    "/mppi/status", "/cmd_vel", "/odom", "/my_car_vel", "/mm/joint_states",
    "/piper_execution_state", "/mm_controller_node/trajectory_progress",
    "/dynamic_points",
    "/dynamic_obstacle_tracker/motion_qualified_track_count",
    "/dynamic_obstacle_tracker/input_age", "/tf", "/rosout",
    "/livox/lidar", "/cloud_registered", "/livox/lidar_no_ground",
    "/velodyne_points", "/velodyne_points_mapping", "/mppi/collision_snapshot",
]
# 只在发过导航目标、车或臂动过、出现过限速时才会有；缺失只提示
EXPECTED = [
    "/move_base_simple/goal", "/planning/trajectory", "/planning/safety_speed_limit",
    "/joint_ctrl_single", "/tracking_fault", "/experiment/marker",
]


def main(out):
    counts = collections.Counter()
    span = [None, None]
    bad = []
    for path in sorted(glob.glob(os.path.join(out, "*.bag"))):
        try:
            with rosbag.Bag(path) as bag:
                for topic, info in bag.get_type_and_topic_info().topics.items():
                    counts[topic] += info.message_count
                if bag.get_message_count():
                    s, e = bag.get_start_time(), bag.get_end_time()
                    span[0] = s if span[0] is None else min(span[0], s)
                    span[1] = e if span[1] is None else max(span[1], e)
        except Exception as exc:  # 损坏分段如实报告
            bad.append("%s: %s" % (os.path.basename(path), exc))
    active = sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, "*.bag.active")))
    missing = [t for t in REQUIRED if counts[t] == 0]
    if span[0] is not None:
        print("录制时长 %.1f s" % (span[1] - span[0]))
    for topic in sorted(counts):
        print("%8d  %s" % (counts[topic], topic))
    print("必需话题缺失: %s" % (", ".join(missing) if missing else "无"))
    quiet = [t for t in EXPECTED if counts[t] == 0]
    if quiet:
        print("提示，以下话题无消息（未发目标/未动作时正常）: " + ", ".join(quiet))
    if active:
        print("未正常关闭（需 rosbag reindex 后再用）: " + ", ".join(active))
    for line in bad:
        print("读取失败: " + line)
    print("结论: " + ("通过" if not (missing or active or bad) else "有问题，见上"))
    return 0 if not (missing or active or bad) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

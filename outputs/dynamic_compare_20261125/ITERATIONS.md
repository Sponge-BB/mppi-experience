# 各轮尝试及复测

## 单人横穿

同一条 3 米直线、相同起始条件和雷达模型。时间从下发目标开始，路程和倒车统计到首次确认到达或记录截止。“离场后多走”取最后一个人离开后，底盘实际路程减去当时到底盘目标的直线距离。间隙按整机几何计算。

| 改动及轮次 | 结果 | 用时（秒） | 实走（米） | 倒车（厘米） | 最大横移（米） | 离场后多走（米） | 最近间隙（米） | 原始记录 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 实验前 MPPI，正式 | 到达 | 66.76 | 7.02 | 21.52 | 2.30 | 3.60 | 0.80 | [记录](rviz_runs/current/crossing/result.json) |
| 实验前 MPPI，复测 | 到达 | 68.16 | 5.43 | 25.76 | 1.45 | 1.92 | 0.78 | [记录](rviz_runs/repeats/current_crossing_2/result.json) |
| 只调整新旧路线交接的时间 | 到达 | 52.50 | 7.06 | 27.09 | 2.30 | 3.49 | 0.78 | [记录](runs/handoff/crossing_1/result.json) |
| v1，增加横穿等待动作 | 到达 | 59.74 | 7.34 | 22.47 | 2.32 | 3.90 | 0.76 | [记录](runs/crossing-yield-v1-r1/result.json) |
| v2，等人时控制倒车距离 | 到达 | 70.98 | 6.82 | 2.80 | 2.31 | 3.83 | 0.72 | [记录](runs/crossing-yield-v2-r1/result.json) |
| v2，复测 | 到达 | 61.18 | 6.71 | 1.02 | 2.31 | 3.73 | 0.65 | [记录](runs/crossing-yield-v2-r2/result.json) |
| v2，另试更细的车头朝向搜索 | 到达 | 50.49 | 6.77 | 0.50 | 2.31 | 3.77 | 0.67 | [记录](runs/crossing-yield-v2-yaw045-r1/result.json) |
| v3，添加朝行人身后走的小弧线 | 到达 | 50.78 | 6.75 | 0.21 | 2.30 | 3.76 | 0.66 | [记录](runs/crossing-yield-v3-r1/result.json) |
| v3，第一次复测 | 到达 | 58.17 | 6.71 | 1.87 | 2.30 | 3.70 | 0.66 | [记录](runs/crossing-yield-v3-r2/result.json) |
| v3，独立目录复测 | 到达 | 55.17 | 7.08 | 10.48 | 2.31 | 4.09 | 0.64 | [记录](rviz_runs/repeats/v3_crossing_2/result.json) |
| v3，另试不同的全身搜索起始样本 | 到达 | 50.58 | 6.73 | 0.13 | 2.31 | 3.75 | 0.67 | [记录](runs/rrt-v3/crossing_1/result.json) |
| v4，加入高位障碍收臂保护 | 截止未到达 | 94.89 | 3.33 | 1.41 | 1.89 | 2.69 | 0.66 | [记录](rviz_runs/v4/crossing/result.json) |
| v4，复测 | 到达 | 52.57 | 6.79 | 2.43 | 2.30 | 3.79 | 0.66 | [记录](rviz_runs/repeats/v4_crossing_2/result.json) |
| v5，新收臂需要近时雷达回波 | 到达 | 56.29 | 6.82 | 0.28 | 2.36 | 3.83 | 0.66 | [记录](rviz_runs/v5/crossing/result.json) |
| v5，复测 | 到达 | 64.17 | 6.82 | 2.99 | 2.31 | 3.76 | 0.66 | [记录](rviz_runs/repeats/v5_crossing_2/result.json) |

横穿前段的变化从几次复测都能看出。实验前两轮分别倒车 21.5、25.8 厘米。改了避让候选后，仍有个别周期会倒车，但累计距离缩短。总用时和最终绕行距离有明显的轮间波动。实验前同一版本的两次测试中，路线已经相差约 1.59 米。主表保留预定的首轮。[逐轮底盘与机械臂指标](analysis/all_trials.json)

把新旧路线交接的等待单独加长，仍然倒车 27.1 厘米。更换全身随机搜索的起始样本，v3 的实走从 6.75 米变为 6.74 米。在一个专门记录地图的横穿轮里，人离场后约 0.36 秒，运动预测点数已经是零，但控制器接收的地图沿着人的横穿线还有一片障碍。在该截面两侧各 1.5 米内，按 2.5 厘米间隔试位置，每 10 度试一个车头朝向，4,356 个姿势里连固定车身都没有一个能通过。这个结论对应采样的截面和时刻。[地图截面图](runs/crossing-yield-v2-yaw045-r1/crossing_field_section.png) · [实测地图与计算方式](runs/crossing-yield-v2-yaw045-r1/crossing_field_geometry.json)

## 高位移动箱体

箱体底面高 1.05 米，以 0.10 米/秒靠近。负的厘米数表示仿真碰到的第一帧里，两模型表面已经相交。

| 改动及轮次 | 结果 | 首次接触（秒） | 机械臂最小间隙（厘米） | 截止或接触时距终点（米） | 原始记录 |
|---|---|---:|---:|---:|---|
| 原生 REMANI | 碰撞 | 8.21 | -0.1 | 1.97 | [记录](baseline/current-native/arm_moving/result.json) |
| 实验前 MPPI | 碰撞 | 7.40 | -0.1 | 1.89 | [记录](rviz_runs/current/arm_moving/result.json) |
| 降低慢速目标识别门槛 | 碰撞 | 7.56 | -0.1 | 1.89 | [记录](runs/slow_movers/arm_moving_1/result.json) |
| 只改横穿的 v3 | 碰撞 | 7.75 | -0.1 | 1.89 | [记录](runs/arm-moving-v3-r1/result.json) |
| 单独测试提前收臂 | 截止未到达 | — | 2.6 | 1.83 | [记录](runs/arm-clearance/arm_moving_1/result.json) |
| 合并两项改动的 v4 | 截止未到达 | — | 2.4 | 1.76 | [记录](rviz_runs/v4/arm_moving/result.json) |
| v4 复测 | 截止未到达 | — | 0.4 | 0.08 | [记录](rviz_runs/repeats/v4_arm_moving_2/result.json) |
| v5，新回波确认 | 碰撞 | 13.55 | -0.0 | 2.20 | [记录](rviz_runs/v5/arm_moving/result.json) |
| v5 复测 | 到达 | — | 2.5 | 0.03 | [记录](rviz_runs/repeats/v5_arm_moving_2/result.json) |

单独开启高位保护的试验里，第一次停车收臂指令在本次数值仿真开始后 4.585 秒发出，5.475 秒时底盘实测速降低到 0.02 米/秒以内。前段机械臂最高点从 1.174 米降到 1.024 米。慢层随后仍要求手臂回到原姿势，原生控制器五次因手臂偏离参考而暂停整机进度。快层和慢层分别要求收臂和复位，最终未能恢复到终点。[收臂实测](runs/arm-clearance/arm_moving_1/arm_clearance_analysis.json) · [两层控制日志](runs/arm-clearance/arm_moving_1/launch.log)

## 重做实验和查看每轮

从工作空间运行下面的命令会生成独立的新试次。将 `v5` 换为 `native` 可运行当前工程的原生 REMANI 跟踪器。场景还可取 `headon`、`arm_moving`、`sequence`。

```bash
bash outputs/dynamic_compare_20261125/replay.sh v5 crossing
```

[本次四场正式报告](RESULTS.md) · [v3 四场结果](analysis/comparison_v3_overview.png) · [v4 四场及回归](RESULTS_v4.md) · [v5 四场结果](analysis/comparison_v5_overview.png) · [RViz 回放启动方式](review/README.md)

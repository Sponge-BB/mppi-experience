# 实车避障问题分析与待修方案（2026-11-25）

给后续负责改代码的 agent。本目录只放分析结论和证据，不含运行代码改动。
动手前先读工程根目录 `AGENTS.md`：每轮只改一个问题，改前存基线、改后存版本，登记 `rollback/VERSIONS.tsv`。

## 1. 数据来源

| 录包 | 运行版本 | 说明 |
|---|---|---|
| `experiments/online_remani_validation/results/real_test_20261125-123127` | `20261125-104832-filter-front-self-return`（Piper 3%） | 4 次导航，第 4 次目标被放弃 |
| `experiments/online_remani_validation/results/real_test_20261125-151031` | `20261125-145924-piper-speed8`（Piper 8%） | 修复后复测；planner SHA `e5a2a8b9…` 与部署一致 |

两份录包的 `meta/bag_check.txt` 都是"结论: 通过"。录包里没有现场标记，时间以录包时间戳为准（t=0 为 core_0.bag 第一条消息）。
录包工具：`experiments/online_remani_validation/real_test_recorder/record_real_test.sh`（版本 `20261125-122600-real-test-recorder`）。

## 2. 已修复（离线通过，实车部分验证）

| 问题 | 版本 | 实车结果（151031 录包） |
|---|---|---|
| 快层障碍停车 0.6 s 超时后发 `/tracking_fault`，慢层在同一张地图上连续失败 5 次后放弃目标 | `20261125-145846-retry-exhausted-keep-goal`（父 `20261125-145205-before-retry-exhausted-goal`） | 6 次撤轨都保留了目标，没有 "Give up current target"；目标 2 两次人挡路分别在 1.1 s、0.4 s 内恢复并到达 |
| Piper 3% 档实测关节速度最高约 0.098 rad/s，低于 MPPI 的 0.15 rad/s 和慢层参考 p95 的 0.165 rad/s | `20261125-145924-piper-speed8`（父 `20261125-145909-before-piper-speed8`） | 8% 档实测峰值 0.193 rad/s，p99 0.120 rad/s，约为 3% 档的 2 倍，低于线性估算的 2.7 倍；机械臂长时间滞后基本消失 |

问题 1 的改动在 `remani_replan_fsm.cpp` 的 `trackingFaultCallback`：MPPI 模式下改调 `beginTransientObstacleRecovery()`。
编译时连带重链接的 `libplan_env.so`、`libtraj_opt.so`、`libpath_searching.so` 已从 `rollback/20261123-134806-migrate-x86/workspace-native.tar.gz` 恢复为原 SHA。以后重编 planner 也要核对这三个库。

## 3. 待修问题（按优先级）

### P1 车头 MID360 自身回波漏过过滤，在车身内生成占据，导致硬停后卡住（已查明，待修）

证据（151031 录包）：
- 41.94 s `[LiveCollisionStop]`：命中格 `voxel_center=[0.025,-1.625,0.225]`，车体在 (0.053,-1.829)，碰撞的是车头 `base_sphere=14`，`distance=0.147 < threshold=0.155`，`gear=-1`（倒车中）。
- 41.79 s 建图点云 `/velodyne_points_mapping` 里，车头雷达后上方有 1 个点，雷达坐标 (-0.090,-0.018,0.106)。
- 随后约 26 s 一直报 "No validated transient-stop recovery candidate"，A* 报 "start (0:car-obstacle) is not free"，到 67.7 s 才发出恢复轨迹。
- 全程统计：原始 `/livox/lidar_no_ground` 3894/3899 帧含这条回波，与车前有没有人无关；过滤后漏进建图点云 4/3874 帧（41.8、45.2、335.0、372.5 s）。

原因：`src/mm_remani/scripts/velodyne_transformer.py` 的 `front_mount_echo_indices()`，右侧回波带条件为 `diagonal = x+z ≤ 0.012`。漏掉的点 x+z = 0.016，超出 4 mm。

为什么有人挡路时才表现出来：车正常前进时会很快离开这个点，后续扫描把它清掉。有人挡路时车会减速、停车、倒车或原地转，车头又压回这个点，于是判成碰撞。这个点在车身内部、紧贴雷达后方，推断后续光线难以经过它，所以长时间清不掉。"难清除"这一条还没回放验证。

修改方案：
1. 右侧回波带 `diagonal` 上限 0.012 → 0.020。左侧回波带用 4 个漏点核对，有漏再按实测放宽，并保留余量。
2. 不要改 `inner` 车身盒（base_link x 0.15–0.245、|y| ≤ 0.065、z −0.01–0.20）。它保证车外的点不会被删。
3. 更新 `src/mm_remani/test/test_robot_self_filter.py`，加入这 4 个漏点作为必须删除的样例，原有的车外保留样例必须继续通过。

验收：
- 用 151031 和 123127 两份录包的 `/livox/lidar_no_ground` 加 TF 回放过滤：4 个漏点全部删除；车身盒以外的点数与改前逐帧一致。
- 回放 41.94 s 那次停车，命中格不再出现。
- 改的是 Python 节点，直接从 src 加载，不需要编译。部署记录照旧。

### P2 271–289 s 停车 18 s 的原因还没核对
- 270.5 s 出现 `obstacle_stop_retry_exhausted`，之后 18 s 一直是 `native_reference_cancelled`。
- 先查这段的 `[LiveCollisionStop]` 命中格是否也在车身内，即是否与 P1 同源。如果是 P1，修完 P1 后复测即可。如果命中的是车外真实障碍，再看下面的 P4。

### P3 Piper 关节反馈周期性中断约 280–365 ms
- 123127 录包 188.4 s 一次 283 ms；151031 录包 252.8 s 一次 365 ms、329.8 s 一次 356 ms。日志为 `Piper feedback path delays: ('joint_sample','entry_gap')`。
- 后果：超过 300 ms 的硬停时限，控制器暂停发命令，自过滤和预测层判定输入过期，约 1 s 后自行恢复。
- 原因未查。先查 `src/piper_ros/src/piper/scripts/piper_ctrl_single_node.py` 的 CAN 读取线程和锁等待，再对照录包 `meta/sysmon.tsv` 和 `meta/top.txt` 里同一时刻的 CPU 负载与频率（CPU0 为 powersave 调频）。没有证据前不要改超时阈值。

### P4 快层 0.6 s 停车窗口偏短，人短暂停顿就撤轨（低优先级）
- 151031 录包共撤轨 6 次；慢层局部修复 "No planning-layer-free local target found" 156 次，基本只能靠快层。
- P1 修复后目标不会丢，影响只剩走走停停。等 P1 实车复测后再决定是否调整 `bounded_obstacle_stop_retry_s`（`exp0_real_predict.launch`，当前 0.60）。

### P5 待机时候选判碰撞（未核实）
- 151031 录包到达目标后的待机段（158–265 s、320–378 s）共 98 次无可行候选，外部最小间隙最低 −0.57 m。
- 可能是操作员站在车旁，也可能是 P1 那种假占据。335.0 s、372.5 s 两次漏点正好落在待机段。P1 修复后看是否消失。

## 4. 已排除

- 延迟：地图时效 155–216 ms；规划耗时正常模式约 20–30 ms，整机备选模式 85–126 ms，在 140 ms 预算内但余量小。
- 动态预测：123127 和 151031 两份录包都识别出了运动目标，`/dynamic_points` 有输出。09:34 那次全程为空的情况没有再出现。

## 5. 本目录文件

- `scripts/rt_analyze.py`：每秒一行的时间线分析，只读。用法：`python3 scripts/rt_analyze.py <录包目录> > 输出.txt`，需要先 source ROS 和工作区的 `devel/setup.bash`。
- `outputs/timeline_real_test_20261125-123127.txt`、`outputs/timeline_real_test_20261125-151031.txt`：两份录包的时间线、事件列表和 WARN/ERROR 日志汇总。

## 6. 上车测试流程

1. 启动 `roslaunch livox_ros_driver2 msg_MID360.launch` 和 `roslaunch mm_remani exp0_real_predict.launch`。
2. 运行 `bash experiments/online_remani_validation/real_test_recorder/record_real_test.sh`，看到 READY 后再发目标。
3. 可选：用 `mark.sh '描述'` 打现场标记。结束时只按一次 Ctrl+C，看到"结论: 通过"才说明数据完整。
4. 只有实车通过后，才能把版本状态标为"实车验证通过"。

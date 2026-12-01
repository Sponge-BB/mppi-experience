# 无 MPPI 实车对照

在 NUC 上照常启动 MID360，hai 端继续使用原来的 RViz。切换实验组前，在上一组的启动终端按 `Ctrl+C`，等进程退出。无 MPPI 组在 NUC 的前台启动，结束时同样按 `Ctrl+C`。

```bash
roslaunch remani_real_no_mppi exp0_real.launch
```

另一组沿用 `roslaunch mm_remani exp0_real_predict.launch`。本包的 `launch/exp0_real.launch` 固定选用原生控制，集中管理实验参数、执行器和 RViz 障碍物显示。两组共用工作空间里的雷达处理、地图、REMANI 慢层规划器和底层驱动。

## 这组如何行驶

在 hai 的 RViz 中照常点 2D 导航目标。原生 REMANI 规划器生成全身轨迹，`mm_controller_node` 根据反馈决定沿轨迹走到哪一步，`real_base_tracker` 计算底盘跟踪速度。机械臂跟随同一条原生轨迹。当行人挡路时，这一组依赖慢层限速、停止和重新规划。障碍物仍按 4 米、1.5 秒预测，RViz 仍显示框和方向箭头。

`scripts/native_execution.py` 把原生速度和关节参考交给真实驱动。它在放行前核对慢层接纳的目标点、轨迹第一段和控制器实际执行的轨迹标记。新目标、规划中止、反馈中断或停车限速都会阻断旧的底盘指令。新的有效参考和反馈恢复后可继续。Piper 驱动报告锁定停止时，需按原驱动流程处理。

两组都使用 3% 的 Piper 导航档位、原生待机动作、0.30 秒的硬件指令超时，同一套速度上限和关闭夹爪的设置。本包只从共用限值文件读取底盘与关节的速度和加速度。专属执行器每 20 毫秒检查底盘，关节目标至少间隔 150 毫秒，并限制在实际反馈前方 0.028 弧度内。收到 Piper 对关节指令生效的反馈后，底盘才会放行。MPPI 组在每次优化决策后发送动作，并额外检查候选轨迹和刹停过程。对照结果包含这两种跟踪与执行方式的差别。

## 录包时看哪些量

| 话题 | 可以看出什么 |
| --- | --- |
| `/move_base_simple/goal`、`/remani_planner_node/goal_point` | RViz 点击的位置、慢层已接纳的位置 |
| `/planning/trajectory`、`/mm_controller_node/trajectory_progress` | 路有无更新或中止，控制器沿哪条轨迹走了多远 |
| `/dynamic_points`、`/planning/safety_speed_limit` | 当前观测到的人和慢层限速 |
| `/native_tracking/base_velocity`、`/mm_controller_node/joint_cmd` | 原生跟踪器想发给底盘和机械臂的中间指令 |
| `/native_execution/status`、`/piper_execution_state` | 对照组等待、停车或跟踪的原因，以及驱动的有效反馈 |
| `/cmd_vel`、`/joint_ctrl_single` | 实际送给底盘串口驱动和 Piper 驱动的 ROS 指令 |
| `/my_car_vel`、`/odom`、`/mm/joint_states` | 底盘回传速度、实测位姿和六个实测关节角 |

要只看日志、感知和参考轨迹，可运行 `roslaunch remani_real_no_mppi exp0_real.launch hardware_enabled:=false`。该模式关闭本包的两个硬件驱动及其指令输出，实车反馈可由录包或已有传感器提供。

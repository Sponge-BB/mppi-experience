# 当前工程与验证状态（2026-11-30）

本仓库采用工作空间布局：`src/` 对应当前 `/home/h/remani_ws/src` 全套 REMANI + WholeBodyMPPI 源码、驱动、配置、launch、模型与单测；`experiments/` 与 `outputs/` 包含历次仿真与离线回放脚本、验证报告、对比统计及关键可视化 GIF/图表。

## 当前运行代码版本

- **当前版本**：`20261130-231946-native-stopped-goal-recovery`
- **直接可回退父版本**：`20261130-212032-mppi-forward-gear-capture`
- **前序版本链**：
  - `20261130-202409-mppi-checked-side-cruise`（MPPI 侧绕升档巡航 0.16 m/s、长预演运动端点对齐与防反打角速度过渡）
  - `20261130-183802-native-detour-rejoin`（慢层重接剩余路长统一计算与 3.2 m 局部前瞻回正）
  - `20261130-173741-mppi-diagonal-obstruction-arcs`（快层温和弧优先与斜向外绕引导角约束）
  - `20261130-164057-reject-opposite-start-gear`（前端 KinoA* 拒绝移动交接异号首段挡位）

## 验证结果与实车边界

- **离线与 ROS 闭环验证通过，待实车最终验收**（离线通过不等于实车验证通过）：
  - 505 项 Python 单元测试、167 项原有 C++ gtest、2 项交接测试及新增 2 项恢复 CTest 全部通过。
  - 偏侧停人、横穿小车、连续两趟正中停人共四趟 120 秒完整 ROS 闭环均无物理碰撞，全部发出 `/planning/finish` 并稳定保持终点位姿（结单后位置/航向/关节超容差帧数均为 0）。
  - 详细验证记录见 `outputs/native_terminal_recovery_20261130/验证报告.md` 与 `outputs/mppi_forward_capture_20261130/验证报告.md`。

## 上传说明与恢复边界

- 本次同步保留远端原有历史提交与旧归档文件，增量更新当前工作空间 `src/` 全部源码测试及新增轻量实验脚本/报告（清单见 `UPLOAD_MANIFEST_20261130.json`）。
- 原始大体积 `.bag`、`build/`、`devel/`、`.pcd`/`.ply` 原始大点云、`rollback/` 压缩归档、日常 ROS 环境日志及私人讲稿材料保留在本机不上传。
- 新环境恢复需配置 ROS Noetic、OMPL、Eigen3、Piper SDK 及 Livox 驱动依赖，并在干净 catkin 构建目录下重新编译；源码回退不能替代固件、CAN 或控制器持久参数恢复。

# 实车 RViz 搜索显示

实车启动预测节点后，在连接同一 ROS master 的显示电脑运行：

```sh
roslaunch mm_remani exp0_real_predict_rviz.launch
```

在显示面板里可以分别开关 `MPPI 搜索` 和 `MPPI 实发预测`。橙线和淡红线分别表示可行与未通过的底盘搜索候选。车头轨迹和末端点来自同一批候选的实际位置与航向，原地旋转时也能看清分叉。绿色是本周期实发命令对应的底盘预测，粉色是该预测的机械臂末端轨迹。实车现有搜索数据包只导出候选底盘的 x、y、yaw，界面据此显示底盘候选。

在工作区加载 `devel/setup.bash` 后可以用带真实搜索数据的闭环录包复核。脚本使用私有 ROS 主节点和独立显示进程。输入是含 `/mppi/search_rollouts`、`/mppi/prediction_rollouts` 的 `planning.bag`，以及同目录的 `planner_params.yaml`。录包中须含同周期兼有可行/不可行候选的交付，以及稍后的拒发和空搜索帧。

```sh
python3 experiments/crossing_iso_20261202/rviz_evidence/check_real_display.py /path/to/run/planning.bag
```

`result.json` 是本次离线验证的实测输出。发送到隔离显示节点前只替换消息时间戳，按原包核对所有候选路径、车头末端和实发中心线。此项验证未连接实车或 CAN。

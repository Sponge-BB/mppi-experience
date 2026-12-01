# 看这次 REMANI 怎么选路

开机后，先打开上一层的 [实验结果](../RESULTS.md)。那里按场景列出了 RViz 动画。想旋转视角、放大机械臂或开关图层时，再打开交互回放。

## 在有桌面的工作空间看

在已加载工程 ROS 环境的终端，从工作空间根目录运行下面这条命令。RViz 连上后自动播放，在启动终端按 Ctrl+C 结束。

```bash
roslaunch -p 11476 outputs/dynamic_compare_20261125/review/planning_review.launch scene:=crossing group:=native
```

| 参数 | 可选值 |
|---|---|
| `scene` | `crossing` 单人横穿、`headon` 双人迎面经过、`arm_moving` 高位障碍向机械臂靠近、`sequence` 先迎面再横穿 |
| `group` | `native` 当前工程原生 REMANI 跟踪、`current` 实验前的 MPPI、`v5` 或 `candidate` 最终 v5（有新雷达回波支持才启动收臂）、`v4` 仅凭地图启动收臂、`v3` 仅含横穿改动 |
| `rate` | 默认 `1.0`，例如追加 `rate:=0.5` 可以半速看换线 |

## 在 hai 屏幕看，NUC 播放

第一次在 hai 的本地桌面终端执行一次，解压到自己的主目录。回放沿用这个工程在 hai 上已配好的机器人模型。

```bash
scp h@192.168.137.122:/home/h/remani_ws/outputs/dynamic_compare_20261125/review/hai-viewer.tar.gz ~/ && tar -xzf ~/hai-viewer.tar.gz -C ~
```

每次先在 NUC 工作空间终端启动数据播放。

```bash
ROS_IP=192.168.137.122 roslaunch outputs/dynamic_compare_20261125/review/planning_review.launch gui:=false scene:=crossing group:=native __master:=http://192.168.137.122:11476
```

然后在 hai 的本地桌面终端打开 RViz。NUC 会等这个窗口订阅路线之后才开始播放。

```bash
ROS_IP=192.168.137.107 roslaunch --wait ~/remani_planning_review/viewer.launch __master:=http://192.168.137.122:11476
```

## 画面怎么读

- 浅蓝点和短线是慢层搜索时检查过的车头位置和朝向，前端路径、优化路点各有自己的显示开关。
- 橙色路线是规划器刚发出的路线。控制器反馈自己已经跟上这条路线时，它变为蓝色。新路线尚未接管时，可以同时看见它和原来正在跟的蓝线。
- 灰色保留最初路线，绿色是底盘根据位置反馈已经走过的路。品红色短线显示 MPPI 当下选择的底盘预测。
- 深橙色箱体表示仿真中的实际障碍物。规划器和控制器依据模拟雷达观测做决定。包内的位姿、搜索点和换线时间都来自本轮仿真。

回放使用单独的 ROS 主站 11476。图形窗口只重发显示相关的话题。要从头运行算法，可在工作空间用 `bash outputs/dynamic_compare_20261125/replay.sh native crossing`。新的记录会保存到实验目录的 `repeats` 中。

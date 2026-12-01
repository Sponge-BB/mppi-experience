当前工程的实时 RViz 数值仿真
==========================

当前 NUC + hai 行人避障实验
-------------------------
首次使用时，在 hai 桌面的本地终端复制显示入口一次（沿用 hai 上已有的模型和 RViz 配置）：

  scp h@192.168.137.122:/home/h/remani_ws/src/mm_remani/launch/pedestrian_rviz.launch ~/

每次实验，先在 NUC 终端（可以从 hai 用 SSH 登录）执行：

  roslaunch mm_remani pedestrian_sim.launch __master:=http://192.168.137.122:11466

再在 hai 桌面的本地终端执行：

  roslaunch --wait ~/pedestrian_rviz.launch __master:=http://192.168.137.122:11466

NUC 提示 READY 后，在 RViz 选 Publish Point，点击机器人开始默认 3 米路线，也可以用
2D Nav Goal 指定目标。运行日志会显示在 NUC 的启动终端。按一次 Ctrl+C 即可提前结束
并保存记录；默认从点击开始计时，65 秒后自动结束。在 hai 的终端按 Ctrl+C 关闭 RViz。
下一轮重新执行上面两条 roslaunch 指令。每轮的节点日志和数据都保存在
experiments/rviz_dynamic_sim/results/<本次时间>/。两条命令中的 __master 指定仿真专用端口。

以下为迁移前 l + hai 的对照实验记录
---------------------------------

在 l 端运行算法和数值机器人，在 hai 端显示 RViz。两组使用相同的
底盘/六关节位置伺服、点云生成、障碍真值和碰撞检查。
native = 当前工程关闭 MPPI，使用 REMANI 原控制桥接链；不是另取一个
未经修改的上游仓库。mppi_arm = 当前 REMANI + 全身 MPPI。

启动（l 端终端，每次只启动一个场景）：

  cd /home/l/remani_ws
  source /opt/ros/noetic/setup.bash
  source devel/setup.bash
  rosrun mm_remani run_dynamic_rviz_sim.py --scene arm_box --group mppi_arm --goal-x 3.0

启动画面（hai 端终端）：

  bash /home/hai/remani_rviz_sim_20261117/experiments/rviz_dynamic_sim/start_hai_rviz.sh

若 RViz 在仿真启动之前打开，出现等待 master 对话框，待 l 端启动后点击 Retry。
每次切换场景、重新启动 l 端仿真 master 后，也关闭原仿真 RViz 窗口，
重新执行 hai 命令。ROS1 的旧 RViz 连接可能残留上一次画面，不能据此判断新一轮状态。

看到初始机器人和地图后，点击 hai 端 RViz 顶部的 Publish Point，再点一下
机器人模型或可见的点云表面。这个点击只表示开始，目标取 --goal-x（默认正前方3米）。
也可以直接用 2D Nav Goal 拖出自己的目标，一次操作即可开始。
等待期间机器人保持初始姿态，地图和 TF 正常刷新；实验时长从开始后计算。
初始机械臂姿态从当前 exp0_real.launch 的 fsm/init_state 读取，native 和 mppi_arm
使用同一组实车待机角。当前为 [0, 29.85, -60.098, -0.002, 54.276, 0.003] 度。
arm_box 和 head_on 的 MPPI 总预测时域均为1秒：10步，每步0.1秒，控制频率10Hz。
只在本RViz入口覆盖；实车mppi.yaml保持原设置。动态障碍预测有效期仍为2秒，
每条候选还必须覆盖观测年龄及自身制动尾迹。关闭MPPI的native组不使用该时域。

切换场景/对照组：先在 l 端 Ctrl+C 停止当前仿真，再重新运行启动命令。
  --scene arm_box  运动0.1m后再过2秒，在伸出机械臂前缘1m处出现高箱。
                   高箱沿世界 X、Y、Z 尺寸为 0.30×0.50×0.25m，底面离地1.05m。
                   早期四组对照中的高箱横向长度为0.40m。
  --scene head_on 同样按实际运动触发，在前方2.2m出现0.40×0.40×1.45m箱体，
                   以0.18m/s迎面移动。若真值检测到碰撞，冻结运动并保留画面。
  --scene empty   空场导航。
  --group native  关闭 MPPI；其余场景、初姿和传感设置相同。
  --duration 60   从实际开始起运行60秒后自动结束；默认0，持续到Ctrl+C。
  --auto-start    无人值守批量实验用。就绪后自动执行预设目标。

自动对照试验的目标为初始朝向正前方 x=3m、y=0。
围墙范围 x∈[-4,4]m、y∈[-3,3]m，目标与墙留出整机空间。
障碍按首次实际前进方向生成，一次启动只含一个障碍事件，重复请重启该仿真。

画面内容：
  Actual URDF robot：原实车 mm.urdf + robot_state_publisher，显示完整机器人。
  Robot collision spheres：当前碰撞模型，可勾选与URDF对照。
  REMANI planned route：蓝色点列显示原生规划器发布的底盘路线，重新规划后更新。
  Measured base trajectory：绿色线显示仿真反馈记录的底盘实走轨迹。
  MPPI selected 3D prediction：浅色机器人是仿真反馈，品红机器人是 MPPI
  预演。它用同一条选中预测中的底盘位姿和六个关节角，依次从当前姿态运动到预测
  末刻。两者在预测起点重合。地面蓝紫短线是底盘中心走向，箭头是末刻车头朝向；
  品红线和圆点是机械臂末节参考点的世界轨迹和终点。
  每帧使用原 URDF 网格；显示进程以 15 Hz 在预测采样点间插值，用最多 0.35 秒
  展示一次预测。预测的空间尺度不变，预演速度不能用于测量实车速度。每次只显示
  已下发首步控制的一条方案；新方案替换旧方案，被拒或过期时清除预演。
  默认镜头跟随 base_link，视距3米；当前机器人透明度0.22，预测机器人0.85，
  方便在同一位置分辨预演。停车时两台模型接近重合，导航时才能观察预测摆臂。
  点击开始前没有预测。停车时预测可能缩成一点；底盘运动也会反映在这条三维线上。
  MPPI selected base prediction 可单独显示同一方案的底盘投影。
  障碍橙箱是模拟物体真值；观测点云单独产生，控制器只能接收点云/地图。
  Native组不运行 MPPI，预测层无消息是预期现象。

数据位置：
  experiments/rviz_dynamic_sim/results/<本次时间>/
  state.csv（20Hz）、sensor_visibility.csv（10Hz）、障碍出现事件、
  控制/换轨事件、result.json、session.json、实际使用的参数和launch。
  trial_summary.json / RESULTS.txt 为本轮四组最终记录和结论。
  早期 smoke、head_on_native 等无效调试轮次保留，但不纳入最终四组对照。

模型与边界：
  使用 src/my_description/robot/mm.urdf，六臂关节直接显示测量角度。
  轮子仅外观显示，未积分滚动角；夹爪保持0位。底盘位置与臂角均闭环变化。
  默认 ideal 表示完整的采样表面可见，用于先检查算法本身；可用
  --sensor-model mid360 检查-7°至52°几何视场和箱体遮挡。
  无反射率、噪声、自遮挡或机械接触动力学，不能等同实车验证。
  数值积分5ms，反馈延迟20ms，关节位置伺服含滞后和速度/加速度约束。
  碰撞后冻结是结果显示机制，不是避障成功，也不再把冻结时间算作导航卡顿。

隔离与资源：
  只启动独立 master 11466 和 /sim/cmd_vel、/sim/joint_ctrl_single。
  不启动雷达/CAN/机械臂/实车底盘驱动。实车11311保持独立。
  未修改实车launch、控制器、驱动、外部SDK或原模型文件，无须重新编译。
  hai 独立模型目录包含必要的模型资源；原URDF不改。
  个别原DAE文件的XML属性转义和断链修复只在独立显示资源副本中进行，
  详见 hai-deployment-files.json 的原件/部署件hash记录。
  l 不运行本地RViz、不录大体积rosbag、不导出GIF；有进程内存保护。
  关闭l端仿真用 Ctrl+C；关闭hai端RViz窗口不发送任何运动命令。

最终试验并非全部成功：请看 RESULTS.txt，特别是迎面场景的真实失败记录。
版本和精确回退路径见 rollback/VERSIONS.tsv 的 dynamic-rviz 版本。

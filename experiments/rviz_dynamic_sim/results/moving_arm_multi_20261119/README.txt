本次实验的 RViz 入口（在 l 端 /home/l/remani_ws 执行）

精确回放本次记录
----------------
在有图形桌面的 l 端终端执行以下三行。每次只播放一组。
  cd /home/l/remani_ws
  source devel/setup.bash
  (unset ROS_HOSTNAME; export ROS_MASTER_URI=http://127.0.0.1:11467 ROS_IP=127.0.0.1; roslaunch -p 11467 "$PWD/experiments/rviz_dynamic_sim/results/moving_arm_multi_20261119/replay.launch" scene:=arm_head_on group:=mppi_arm)

scene:=arm_head_on 显示只威胁机械臂的迎面高箱，scene:=multi_crossing 显示三箱交会。
group:=native、group:=mppi_arm、group:=mppi_frozen 依次对应关闭 MPPI 的当前工程 REMANI、REMANI＋全身 MPPI、冻结初始参考的全身 MPPI。
回放在仿真首次接触后保留 1 秒画面，然后循环。可附加 rate:=0.5 慢放，在启动终端按 Ctrl+C 结束。
URDF 底盘、六轴和障碍按同组记录回放。每包只含关节反馈、坐标变换、实走底盘路径和障碍标记。查看在线 MPPI 选中预测请运行下面的闭环入口。

重新运行闭环，hai 端看 RViz
---------------------------
l 端执行
  cd /home/l/remani_ws
  source devel/setup.bash
  rosrun mm_remani run_dynamic_rviz_sim.py --scene arm_head_on --group mppi_arm --goal-x 3.0
第二个场景改为 --scene multi_crossing。当次结果保存到新的时间目录。组别同上。单次冻结运行仅接收一个导航目标。
hai 端沿用既有查看器
  bash /home/hai/remani_rviz_sim_20261117/experiments/rviz_dynamic_sim/start_hai_rviz.sh
看到初始画面后，在 RViz 里用 Publish Point 点击地面或机器人，开始正前方 3 m 的预设任务。这里支持显示实际交付的 MPPI 全身预测。关闭本组用 l 端 Ctrl+C。
闭环计算在隔离 master 11466，记录的本机回放使用 11467。没有接入实车驱动。

文件
----
report/结果.md 和 metrics.json 记录三组对照的运动结果。两个 GIF 是依据实测状态绘制的并排俯视和侧视，不是 RViz 录屏。report/*_rviz.png 是实际 RViz 画面的截图。
每组保留控制日志、障碍轨迹、实际底盘和六轴状态、参数、首次接触详单和 replay.bag。export_replay.py 能从本轮 CSV 再导出全部回放包。_diagnostic 仅存中间方案，未计入正式六组。

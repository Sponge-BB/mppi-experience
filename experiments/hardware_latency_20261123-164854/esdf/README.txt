历史占据数据的 ESDF 距离场计算复测

设备为历史 Jetson Orin Nano Super 开发套件与本次 Core i7-1260P。旧机型号见 experiments/hardware_standby_mppi/feedback02_odometry_failure_kernel.log 第 4 行。两机均使用 GCC 9.4.0 和历史编译脚本的 -O3 -DNDEBUG。当前生产 esdf_worker.cpp 和 esdf_worker.h 与选定的 float32_scratch 源文件 SHA256 一致。

历史对照位于 experiments/online_remani_validation/results/repair_20261117-120602/map/paired_float32_scratch_t3。本次沿用历史 3 线程和原 22 个输入，依照原程序交替运行两种实现，每种先预热 1 轮，再测 5 轮。跨机对比只取两机相同的 float32_scratch 实现，使用相同的帧、轮次和执行顺序。历史实采输入为 16 个 82×82×60 的膨胀占据裁剪，另有 6 个 200×184×60 合成输入。每轮开新进程，帧内计时排除文件读写，包括首次扩容的影响。

实采 16 帧的 80 次测量合并后，worker 计算中位数从 7.4321 ms 降至 4.9049 ms（34.00%），P95 从 10.3265 ms 降至 6.5492 ms（36.58%）。逐帧计算中位数再计算降幅，16 帧降幅的中位数为 33.68%。提交至 worker 返回的中位数从 7.4848 ms 降至 5.0665 ms。所有 22 帧乘 6 轮的跨机原始双精度输出散列均相同。测量范围覆盖本地距离场 worker，真实点云融合、地图发布与机器人执行的时间需另外测量。

comparison.json 记录跨设备计算结果，P95 使用线性插值。raw/ 保存本机两种实现的逐轮原始时间和距离场散列，其中 raw/summary.json 是历史 runner 自动生成的本机两种实现之间的比较。verified_inputs.json 保存对照历史清单核实的 33 项输入和脚本散列；build_evidence/ 保存编译器调用、退出状态、源文件与二进制的散列。

从工作空间运行命令 bash experiments/hardware_latency_20261123-164854/esdf/reproduce.sh 可在新临时目录复现全部测量。脚本使用历史源码、历史输入和原构建/计时代码，输出目录在启动时打印。查看本次报告无需重新编译或运行 ROS。

#!/usr/bin/env bash
# 实车试验只读录包：只订阅话题，不发布任何控制话题。
# 用法：bash record_real_test.sh [输出目录]     停止：在本终端按 Ctrl+C
# 先启动实车 launch，再运行本脚本，看到 READY 后再发导航目标。
set -u
WS=/home/h/remani_ws
HERE="$(cd "$(dirname "$0")" && pwd)"
source /opt/ros/noetic/setup.bash
source "$WS/devel/setup.bash"
: "${ROS_MASTER_URI:?请先设置 ROS_MASTER_URI（上次为 http://192.168.137.107:11311）}"
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${1:-$WS/experiments/online_remani_validation/results/real_test_$STAMP}
[ -e "$OUT" ] && { echo "输出目录已存在，拒绝覆盖: $OUT"; exit 1; }
mkdir -p "$OUT/meta"
OUT=$(cd "$OUT" && pwd)  # 转为绝对路径，后面会 cd 到工作区
FREE_GB=$(df -BG --output=avail "$OUT" | tail -1 | tr -dc 0-9)
[ "$FREE_GB" -lt 30 ] && { echo "磁盘剩余 ${FREE_GB}G，少于 30G，停止"; exit 1; }
rosnode list >/dev/null 2>&1 || { echo "连不上 ROS master: $ROS_MASTER_URI"; exit 1; }
REC=/opt/ros/noetic/lib/rosbag/record
COMMON=(--lz4 --split --duration=60 --size=1024 --repeat-latched --min-space=8G --tcpnodelay)
PIDS=()

meta() {  # 参数、节点、话题、进程快照；$1 为 start 或 end
  local p="$OUT/meta/$1"
  rosparam dump "$p-params.yaml" 2>"$p-params.err"
  rosnode list >"$p-nodes.txt" 2>&1
  rostopic list -v >"$p-topics.txt" 2>&1
  ps -eo pid,lstart,args | grep -E 'roslaunch|rosmaster|_node|\.py' | grep -v grep >"$p-processes.txt"
}

sysmon() {  # 每秒记录负载、调频策略和 CPU 频率；每 5 秒记录一次 CPU 占用前 15 的进程
  local f="$OUT/meta/sysmon.tsv" i=0
  echo -e "wall\tload1\tgovernor_cpu0\tmhz_min\tmhz_max\tmem_avail_kb" >"$f"
  while true; do
    local gov mhz
    gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)
    mhz=$(awk -F: '/cpu MHz/{v=$2+0; if(min==""||v<min)min=v; if(v>max)max=v} END{printf "%.0f\t%.0f",min,max}' /proc/cpuinfo)
    echo -e "$(date +%s.%N)\t$(cut -d' ' -f1 /proc/loadavg)\t$gov\t$mhz\t$(awk '/MemAvailable/{print $2}' /proc/meminfo)" >>"$f"
    if [ $((i % 5)) -eq 0 ]; then
      { echo "=== $(date +%s.%N)"; top -b -n1 -o %CPU | sed -n '7,22p'; } >>"$OUT/meta/top.txt"
    fi
    i=$((i + 1)); sleep 1
  done
}

start_rec() {  # $1 标签  $2 缓冲 MB  其余为话题或 -e 正则
  local tag=$1 buf=$2; shift 2
  "$REC" "${COMMON[@]}" --buffsize="$buf" -O "$OUT/$tag" "$@" "__name:=rt_${tag}_${STAMP//-/_}" \
    >"$OUT/${tag}_recorder.log" 2>&1 &
  PIDS+=($!); echo "$tag $!" >>"$OUT/meta/recorder_pids.txt"
}

# core：控制、状态、跟踪器诊断（小消息全量；正则保证新增诊断话题不漏）
start_rec core 64 -e \
  '/mppi/status' '/mppi/prediction_rollouts' '/mppi/search_rollouts' '/mppi/collision_snapshot_resync' \
  '/cmd_vel' '/odom' '/my_car_vel' '/move_base_simple/goal' '/initialpose' \
  '/planning/.*' '/mm_controller_node/.*' '/remani_planner_node/global_traj.*' \
  '/joint_states_single' '/mm/joint_states' '/gazebo/joint_states' '/joint_ctrl_single' \
  '/piper_execution_state' '/piper_motor_enable_states' '/arm_status' '/end_pose' \
  '/enable_flag' '/gripper_cmd' '/tracking_fault' '/tracking_error' '/traj_start_trigger' \
  '/dynamic_points' '/dynamic_obstacle_tracker/.*' \
  '/map_to_odom' '/map_correction_applied' '/tf' '/tf_static' \
  '/rosout' '/rosout_agg' '/experiment/marker'
# geometry：原始雷达到避障点云四级、预测层与 MPPI 碰撞快照（用于离线回放）
start_rec geometry 256 \
  /livox/lidar /livox/imu /cloud_registered /Odometry /livox/lidar_no_ground \
  /velodyne_points /velodyne_points_mapping \
  /mppi/collision_snapshot /mppi/collision_diagnostic \
  /mppi/prediction_markers /mppi/search_markers /mppi/predicted_base /mppi/predicted_arm \
  /remani_planner_node/grid_map/occupancy \
  /remani_planner_node/grid_map/dynamic_point_swept \
  /remani_planner_node/grid_map/dynamic_prediction_nominal \
  /remani_planner_node/grid_map/dynamic_prediction_nominal_surface \
  /remani_planner_node/grid_map/dynamic_prediction_markers

( echo "master=$ROS_MASTER_URI ROS_IP=${ROS_IP:-未设置} host=$(hostname) ip=$(hostname -I)"; date --iso-8601=ns
  echo "--- 时钟同步（跨机延迟分析需要）"; if command -v chronyc >/dev/null; then chronyc tracking 2>&1; else timedatectl 2>&1; fi
  echo "--- 代码版本"; tail -1 "$WS/rollback/VERSIONS.tsv" | cut -f1
  echo "--- 关键运行文件 SHA256"
  cd "$WS" && sha256sum src/mm_remani/launch/exp0_real.launch src/mm_remani/launch/exp0_real_predict.launch \
    src/mm_remani/config/*.yaml src/mm_remani/scripts/whole_body_mppi.py src/mm_remani/scripts/mppi/*.py \
    src/mm_remani/scripts/velodyne_transformer.py devel/lib/remani_planner/remani_planner_node \
    devel/lib/mm_remani/dynamic_obstacle_tracker_node devel/lib/libplan_env.so devel/lib/mm_controller/mm_controller_node 2>&1
) >"$OUT/meta/start.txt"
meta start
# 关键节点缺失时整段数据不可用（例如误用普通 launch 时没有跟踪器）
for n in /whole_body_mppi /remani_planner_node /dynamic_obstacle_tracker /robot_self_filter \
         /laserMapping /mm_controller_node /real_base_controller /piper_ctrl_single_node; do
  grep -qx "$n" "$OUT/meta/start-nodes.txt" || echo "警告: 节点 $n 未运行，确认是否用 exp0_real_predict.launch 启动" | tee -a "$OUT/meta/start.txt"
done
sysmon & SYSMON=$!

stop_all() {
  trap - INT TERM
  echo; echo "正在停止录包，请等待 bag 收尾（不要再次 Ctrl+C）..."
  kill "$SYSMON" 2>/dev/null
  meta end
  for p in "${PIDS[@]}"; do kill -INT "$p" 2>/dev/null; done
  wait "${PIDS[@]}" 2>/dev/null
  # 本次 master 对应的 roslaunch 日志（含跟踪器 1Hz 拒绝原因、规划器与 MPPI 输出）。
  # 按 /run_id 定位，不用 latest：中途起过其他 ROS 程序时 latest 会指错。
  RUN_ID=$(rosparam get /run_id 2>/dev/null)
  if [ -n "$RUN_ID" ] && [ -d "$HOME/.ros/log/$RUN_ID" ]; then
    cp -rL "$HOME/.ros/log/$RUN_ID" "$OUT/roslog" 2>"$OUT/meta/roslog_copy.err"
    echo "run_id=$RUN_ID" >>"$OUT/meta/roslog_copy.err"
  else
    echo "本机无 run_id=$RUN_ID 的日志目录（launch 可能在其他主机），未复制" | tee "$OUT/meta/roslog_copy.err"
  fi
  python3 "$HERE/check_bags.py" "$OUT" | tee "$OUT/meta/bag_check.txt"
  echo "输出目录: $OUT"; exit 0
}
trap stop_all INT TERM

sleep 8
echo "READY 录包中: $OUT"
echo "打标记: bash $HERE/mark.sh '描述'   （例如：人从左侧进入 / 车停住 / 卡住）"
while true; do
  for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null || echo "警告: 录包进程 $p 已退出，查看 $OUT/*_recorder.log"; done
  sleep 10
done

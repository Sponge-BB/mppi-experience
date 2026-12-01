#!/usr/bin/env bash
set -eu

# The outer roslaunch passes its actual master to each process it starts.
case "${ROS_MASTER_URI%/}" in
    http://192.168.137.122:11466|http://127.0.0.1:11466|http://slave2:11466) ;;
    *) echo '请使用 NUC 仿真 master http://192.168.137.122:11466 启动 pedestrian_sim.launch。' >&2; exit 2 ;;
esac

root=$(cd -- "$(dirname -- "$0")/../../.." && pwd)
runner="$root/experiments/rviz_dynamic_sim/results/overnight_20261123_2308/run_vehicle_pedestrian.py"
duration=$1
shift
profile=()
fixture=pedestrian
for option in "$@"; do
    case "$option" in
        --predict) profile+=(--predict) ;;
        --crossing) fixture=crossing ;;
    esac
done
exec /usr/bin/python3 -B "$runner" --foreground --host-ip 192.168.137.122 --fixture "$fixture" --duration "$duration" "${profile[@]}"

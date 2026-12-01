#!/bin/bash
# Run from the workspace on an unused local simulation port.
set -e
here=$(cd "$(dirname "$0")" && pwd)
workspace=$(cd "$here/../../.." && pwd)
output=${1:-"$here/trials"}
mkdir "$output"
cd "$workspace"
source /opt/ros/noetic/setup.bash
source devel/setup.bash
export ROS_HOME="$output/ros_home"
export ROS_MASTER_URI=http://127.0.0.1:11466
export ROS_IP=127.0.0.1
unset ROS_HOSTNAME
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$ROS_HOME"
for scene in arm_head_on multi_crossing; do
    mkdir "$output/$scene"
    for group in native mppi_arm mppi_frozen; do
        trial="$output/$scene/$group"
        /usr/bin/python3 -sB src/mm_remani/scripts/run_dynamic_rviz_sim.py \
            --scene "$scene" --group "$group" --host-ip 127.0.0.1 --duration 45 \
            --goal-x 3.0 --auto-start --sensor-model ideal --out "$trial" \
            >"$trial.driver.log" 2>&1
        /usr/bin/python3 -B -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); x=json.loads((p/"session.json").read_text()); y=json.loads((p/"result.json").read_text()); print(p.name, y["reason"], round(x["wall_s"],1), flush=True); assert x["reason"]=="plant_finished" and x["hardware_connected"] is False and y["error"] is None' "$trial"
    done
done

#!/bin/bash
set -eo pipefail
source /home/h/remani_ws/devel/setup.bash
export ROS_IP=127.0.0.1 ROS_MASTER_URI=http://127.0.0.1:11466 ROS_HOME=/tmp/remani_dynamic_compare_ros_home
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset ROS_HOSTNAME
exec /usr/bin/python3 -B "$(dirname "$0")/run_scene.py" "$@"

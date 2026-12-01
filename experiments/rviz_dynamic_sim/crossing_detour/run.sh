#!/bin/bash
set -eo pipefail
load_workspace() { source /home/h/remani_ws/devel/setup.bash; }
load_workspace
export ROS_IP=127.0.0.1 ROS_MASTER_URI=http://127.0.0.1:11466 ROS_HOME=/tmp/remani_crossing_cart_ros
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset ROS_HOSTNAME
exec /usr/bin/python3 -B "$(dirname "$0")/run.py" "$@"

#!/bin/bash
set -e
source devel/setup.bash
export ROS_MASTER_URI=http://127.0.0.1:11466 ROS_IP=127.0.0.1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset ROS_HOSTNAME
out=outputs/native_terminal_recovery_20261130
tag=$1
shift
for trial in "$@"; do
  dir=$out/${tag}_$trial
  test ! -e "$dir"
  sha256sum devel/lib/{libpath_searching.so,libtraj_opt.so,remani_planner/remani_planner_node} > "$dir.binaries"
  if [[ $trial == crossing ]]; then
    ROS_HOME=/tmp/remani_crossing_cart_ros /usr/bin/python3 -B "$out/run_crossing.py" --out "$dir" --duration 120 --mppi-detour-prefix > "$dir.log" 2>&1 || echo "$trial fixture returned $?"
  else
    scene=${trial%%[0-9]*}
    /usr/bin/python3 -B outputs/mppi_arc_cruise_20261130/run_standing.py --group mppi --scene "$scene" --duration 120 --out "$dir" --mppi-tree src/mm_remani/scripts > "$dir.log" 2>&1 || echo "$trial fixture returned $?"
  fi
  test -s "$dir/state.csv"
  sha256sum --check --quiet "$dir.binaries"
done

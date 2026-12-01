#!/bin/bash
set -eu
source devel/setup.bash
export ROS_MASTER_URI=http://127.0.0.1:11466 ROS_IP=127.0.0.1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset ROS_HOSTNAME
out=outputs/mppi_forward_capture_20261130
tag=${1:-first}
for scene in ${2:-crossing side center}; do
  if [[ "$scene" == crossing ]]; then
    experiments/rviz_dynamic_sim/crossing_detour/run.sh --out "$out/${tag}_crossing" --duration 70 --mppi-detour-prefix > "$out/${tag}_crossing.log" 2>&1 || continue
  else
    dur=70
    if [[ "$scene" == center ]]; then dur=120; fi
    /usr/bin/python3 -B outputs/mppi_arc_cruise_20261130/run_standing.py --group mppi --scene "$scene" --duration "$dur" --out "$out/${tag}_$scene" --mppi-tree src/mm_remani/scripts >"$out/${tag}_$scene.log" 2>&1 || continue
  fi
done

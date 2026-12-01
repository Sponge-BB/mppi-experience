#!/bin/bash
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
workspace=$(cd "$root/../.." && pwd)
cd "$workspace"
source devel/setup.bash
export ROS_MASTER_URI=http://127.0.0.1:11466 ROS_IP=127.0.0.1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset ROS_HOSTNAME
label=$1
scene=$2
duration=$3
export ISO_SCENE=$scene ISO_PLANNER=${4:-parent} ISO_MPPI=${5:-src/mm_remani/scripts}
case "$scene" in mirror|stopped) mapped=crossing;; *) mapped=$scene;; esac
[[ "$label" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]
test ! -e "$root/runs/$label"
extra=()
if [[ "${ISO_PREPARE_ONLY:-0}" == 1 ]]; then extra+=(--prepare-only); fi
/usr/bin/python3 -B "$root/fixtures/vehicle_profile_fixture.py" "$root/runner/trial.py" --group mppi --scene "$mapped" --duration "$duration" --out "$root/runs/$label" --mppi-tree "$ISO_MPPI" "${extra[@]}" > "$root/logs/$label.log" 2>&1
if [[ "${ISO_PREPARE_ONLY:-0}" == 1 ]]; then exit 0; fi
/usr/bin/python3 -B "$root/runner/measure.py" "$root/runs/$label"
if [ -n "${ISO_CROSSING_OBSERVER:-}" ]; then
    /usr/bin/python3 -B "$root/runner/hints.py" "$root/runs/$label"
    /usr/bin/python3 -B "$root/runner/trace.py" "$root/runs/$label"
fi

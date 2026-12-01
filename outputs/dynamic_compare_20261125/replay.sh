#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
variant=${1:?用法：bash replay.sh native或current或v1或v2或v3或v4或v5或v3-rrt 场景}
scene=${2:?场景：crossing、headon、arm_moving 或 sequence}
case "$scene" in crossing|headon|arm_moving|sequence) ;; *) exit 2;; esac
group=mppi
extra=()
case "$variant" in
  native) group=current-native ;;
  current) ;;
  v1|v2|v3) extra=(--mppi-tree "$here/candidates/$variant/runtime") ;;
  v4|v5) extra=(--mppi-tree "$here/candidates/$variant/scripts") ;;
  v3-rrt) extra=(--mppi-tree "$here/candidates/v3/runtime" --path-library "$here/candidates/rrt/libpath_searching.so") ;;
  *) echo "未知对照组 $variant" >&2; exit 2 ;;
esac
base="$here/repeats"
mkdir -p -- "$base"
new_run=$(mktemp -d "$base/${variant}_${scene}_XXXXXXXX")
exec bash "$here/baseline/run_scene.sh" --group "$group" --scene "$scene" --duration 95 --out "$new_run/trial" "${extra[@]}"

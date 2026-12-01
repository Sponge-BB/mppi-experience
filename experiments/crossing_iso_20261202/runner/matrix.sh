#!/bin/bash
set -e
planner=$1
fast=$2
prefix=$3
shift 3
for pair in "$@"
do
  scene=${pair%:*}
  duration=${pair#*:}
  bash "$(dirname "$0")/run.sh" "${prefix}_${scene}" "$scene" "$duration" "$planner" "$fast"
done

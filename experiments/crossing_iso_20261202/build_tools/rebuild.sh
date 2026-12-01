#!/bin/bash
set -e
lab=$(cd "$(dirname "$0")" && pwd)
workspace=$(cd "$lab/../../.." && pwd)
source "$workspace/devel/setup.bash"
cmake -S "$lab/src/mm_remani_planner/plan_manage" -B "$lab/build" \
  -DCATKIN_ENABLE_TESTING=ON -DCATKIN_DEVEL_PREFIX="$lab/devel" -DCMAKE_INSTALL_PREFIX="$lab/install"
cmake --build "$lab/build" --target remani_planner_node -- -j2
cmake --build "$lab/build" --target test_measured_recovery -- -j1
cmake --build "$lab/build" --target test_checked_motion -- -j1
export CPLUS_INCLUDE_PATH="$workspace/src/mm_remani_planner/traj_utils/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
(cd "$lab/build" && ctest -R 'mppi_checked_motion|native_measured_recovery|native_terminal_pose_replay|native_reverse_shell_replay' --output-on-failure)

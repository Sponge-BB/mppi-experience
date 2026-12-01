#!/bin/bash
set -e
source devel/setup.bash
export ROS_IP=127.0.0.1 ROS_MASTER_URI=http://127.0.0.1:11471
export ROS_HOME=/tmp/remani_native_cpp_suite/ros
mkdir -p "$ROS_HOME"
roscore -p 11471 >"$ROS_HOME/master.log" 2>&1 &
pid=$!
trap 'kill -INT "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for i in {1..50}; do rosparam list >/dev/null 2>&1 && break; sleep 0.2; done
rosparam list >/dev/null
for name in mm_utils-test test_dynamic_point_buffer test_grid_map_parallel test_esdf_worker test_dynamic_obstacle_tracker_core test_execution_capacity test_feedback_source test_moving_handoff_timing test_moving_handoff_geometry; do
  echo "RUN $name"
  "/tmp/remani_native_cpp_suite/$name"
done

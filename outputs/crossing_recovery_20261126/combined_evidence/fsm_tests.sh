#!/bin/bash
set -eu
cd /home/h/remani_ws
source devel/setup.bash
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
test_output=/home/h/remani_ws/outputs/crossing_recovery_20261126/fsm_tests.log
for suite in test_fsm_feedback_phase test_mppi_refresh_event test_mppi_future_handoff test_perception_recovery test_goal_terminal; do
    /usr/bin/python3 -B -m unittest discover -s src/mm_remani/test -p "$suite.py"
done > "$test_output" 2>&1

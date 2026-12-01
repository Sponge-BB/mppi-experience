#!/bin/bash
source devel/setup.bash
export OPENBLAS_NUM_THREADS=1 MPPI_STANDBY_RECORDED_RUN=experiments/online_remani_validation/results/main_standby_20261106/final_current_profile/mppi_arm_s11 PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -B -m unittest discover -s src/mm_remani/test -p 'test_mppi*.py' -v >outputs/mppi_arc_cruise_20261130/regression.log 2>&1

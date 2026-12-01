#!/usr/bin/env bash
set -euo pipefail
workspace=$(cd "$(dirname "$0")/../../.." && pwd)
history="$workspace/experiments/online_remani_validation/results/repair_20261117-120602/map"
stage=$(mktemp -d /tmp/remani_esdf_hardware_XXXXXXXX)
printf 'Temporary benchmark and raw output directory: %s\n' "$stage"
cd "$stage"
mkdir build
cp "$history"/{build_candidate.sh,record_compile_resources.py,run_pair.py,dense_worker_benchmark.cpp,dense_worker_benchmark_float.cpp} .
ln -s "$history"/{baseline,float32_scratch,fixtures} .
cmp "$workspace/src/mm_remani_planner/plan_env/src/esdf_worker.cpp" float32_scratch/esdf_worker.cpp
cmp "$workspace/src/mm_remani_planner/plan_env/include/plan_env/esdf_worker.h" float32_scratch/include/plan_env/esdf_worker.h
bash build_candidate.sh baseline
bash build_candidate.sh float32_scratch
/usr/bin/python3 run_pair.py float32_scratch --pairs 5 --threads 3
/usr/bin/python3 "$workspace/experiments/hardware_latency_20261123-164854/esdf/compare.py" "$history/paired_float32_scratch_t3" "$stage/paired_float32_scratch_t3" > "$stage/comparison.json"

# 在部署父版上复现横穿实验

实验在 ROS Noetic 的数值闭环中运行。需要已构建的工作区父版 `20261201-224722-arm-avoidance-speed`，或能通过 `parent_runtime.json` 校验的等效部署。分支所在 Git 提交的运行代码早于该部署，单独克隆实验仓库不能重建同一组二进制。工作区须有 Python 3.8、ROS Noetic、catkin、CMake、patch 以及父版的编译依赖。

`bootstrap.py` 读取父版的规划器、MPPI、数值车体和配置，校验列出的 SHA256 后，仅在 `$ws/outputs/$name` 创建实验树。重复名称会报错。六份历史仿真夹具按 `fixtures/upstream.json` 校验，依次从 Git 检出目录、指定工作区、固定 Git 提交读取。最后一种读取方式需要本地仓库中存在相应 Git 对象，浅克隆或按需克隆可能需要网络。451 个实车控制参数从父版实际 launch 解析，仓库中仅保存配置项名称。输出的 `inputs.json` 记录所选补丁和父版哈希。

在实验仓库根目录运行以下命令，令 `ws` 指向已部署的父版，实验时长单位为秒。先用父版控制器准备标准横穿场景，以检查依赖和话题映射。

```bash
ws=/path/to/deployed/remani_ws
suite="$PWD/experiments/crossing_iso_20261202"
name=crossing_parent_check
/usr/bin/python3 -B "$suite/bootstrap.py" --workspace "$ws" --name "$name"
lab="$ws/outputs/$name"
ISO_PREPARE_ONLY=1 bash "$lab/runner/run.sh" check crossing 70 parent
```

`$lab/runs/check/trial.launch` 中有实际节点入口和话题重映射，`parameters.yaml` 中有本次参数。去掉 `ISO_PREPARE_ONLY=1` 并换一个试验名，脚本会在独立回环 ROS master 的 11466 端口运行数值车、仿真雷达、实车控制器与规划器。这个端口同一时间运行一趟。可用 `crossing`、`mirror`、`stopped`、`static`、`combined` 选择正常横穿、镜像横穿、横穿后停车、突然出现静物或先横穿再迎面。各场景的几何、速度和触发条件定义在 `fixtures/run_three.py`、`fixtures/traffic.py` 和 `runner/trial.py`。

## 隔离候选与对照

示例显式指定慢层第 2 版、快层补丁。复现其它组合时，将文件名换成实验结果中记录的版本。任一层可用 `none` 表示不应用该层补丁。脚本只对实验副本执行补丁，每个补丁独立相对于部署父版，不逐层叠加。

```bash
name=crossing_candidate_check
/usr/bin/python3 -B "$suite/bootstrap.py" --workspace "$ws" --name "$name" --slow slow-v2.patch --fast fast.patch
lab="$ws/outputs/$name"
bash "$lab/sandbox/rebuild.sh"
planner="$lab/sandbox/devel/lib/remani_planner/remani_planner_node"
fast="$lab/fast/src/mm_remani/scripts"
bash "$lab/runner/run.sh" candidate_crossing crossing 70 "$planner" "$fast"
bash "$lab/runner/matrix.sh" "$planner" "$fast" candidate mirror:70 static:75 combined:110
```

按对应试验选择 `ISO_CROSSING_OBSERVER="$lab/runner/crossing_observer.py"`。设置它会启用实验观测话题 `/experiment/crossing_yield_hint`，并将其纳入录包。纯对照试验保持环境变量为空。例如，检查带观测器的联合场景入口可执行以下命令。

```bash
ISO_CROSSING_OBSERVER="$lab/runner/crossing_observer.py" ISO_PREPARE_ONLY=1 \
  bash "$lab/runner/run.sh" prepare_combined combined 110 "$planner" "$fast"
source "$ws/devel/setup.bash"
/usr/bin/python3 -B "$lab/runner/test_crossing_observer.py"
ISO_MPPI="$fast" OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -B "$lab/runner/test_crossing_pace.py"
```

每趟结束后，`runs/<试验名>/` 内保存 `state.csv`、`control_events.jsonl`、`session.json`、`experiment.json` 和统计结果。后者记录实际加载的控制脚本和规划器哈希。`runner/report.py` 汇总已完成的试验；`runner/hints.py <运行目录>` 从已记录的观测消息中计算横穿提示持续区间。数值闭环有线程调度和感知时序变化，比较转角及成功率时应记录重复次数。

## 第四、五版的实测横移提示

用 `--slow slow-v4.patch` 或 `--slow slow-v5.patch` 配合 `--fast fast.patch` 生成独立工作树，按上文编译，然后为每一趟设置 `ISO_CROSSING_OBSERVER="$lab/runner/crossing_observer.py"`。第四、五版记录的常规场景预算分别是横穿 55～60 秒、镜像 58～65 秒、组合 82 秒、静物 45 秒、半路停车 75～80 秒；每个试次最终采用的场景和结果见试次清单。重跑时名称以 `_repeat` 结尾的正向横穿还会记录原始 `/sim/cloud`，可用独立脚本检查光束是否穿过旧占据格。脚本读取袋文件和数值车真值进行离线审计，真值不进入控制回路。

```bash
source "$ws/devel/setup.bash"
export ISO_CROSSING_OBSERVER="$lab/runner/crossing_observer.py"
bash "$lab/runner/run.sh" crossing_repeat crossing 60 "$planner" "$fast"
mkdir -p "$lab/sandbox/logs"
/usr/bin/python3 -B "$lab/sandbox/audit_free_rays.py" "$lab/runs/crossing_repeat"
/usr/bin/python3 -B "$lab/sandbox/test_crossing_hint.py"
```

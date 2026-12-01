11 月 19 日底盘受阻回避实验复测

从工程根目录执行以下命令。每次使用新的结果目录。三个 Python 程序均为旧机实验原件。
    source devel/setup.bash
    export REMANI_WS="$PWD" HINT=1 DEADLINE_MS=140 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
    ev=rollback/20261119-185134-mppi-base-obstruction/evidence
    output=$(mktemp -d)
    for r in 1 2 3
    do
        /usr/bin/python3 -sB "$ev/verify_column.py" 1.12,0,.14,110 1.12,.22,.14,16 1.12,-.22,.14,16 > "$output/column-$r.log" 2>&1 || break
        /usr/bin/python3 -sB "$ev/verify_crossing.py" > "$output/crossing-$r.log" 2>&1 || break
        /usr/bin/python3 -sB "$ev/remani_obstruction_delivery_20261119.py" > "$output/delivery-$r.log" 2>&1 || break
    done

基准使用 150 ms 控制周期、3 s 预测时域、140 ms 预算。低柱和横穿计时覆盖单步规划、底盘指令限幅和首次动作的保持/制动检查。节点周期试验读生产 WholeBodyNode.cycle 的 cycle_ms，使用内存发布器。各项的旧机日志依次为同一 evidence 目录下 mppi_final_column.log、mppi_final_crossing.log、mppi_final_delivery.log。

summary.json 的低柱 P50 对比先在单轮内计算中位数，再取新机三轮中位数，旁列三轮原值及各轮最大值。横穿 75 拍划为风险前、风险中、风险后三段，旧日志只保存各段首尾的耗时。节点周期每种路径在旧机有一次、新机有三次。所有原日志可观察的非计时字段逐项复核，包括选择、控制、几何及通过情况，浮点绝对误差容限 1e-10。

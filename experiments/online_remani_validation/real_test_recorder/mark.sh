#!/usr/bin/env bash
# 在录包里打一条带时间戳的现场标记（只发布 /experiment/marker 文本，不影响控制）。
# 用法：bash mark.sh '人从左侧进入'
source /opt/ros/noetic/setup.bash
MSG="$(date +%H:%M:%S.%3N) ${*:-mark}"
rostopic pub -1 /experiment/marker std_msgs/String "data: '${MSG//\'/}'" >/dev/null && echo "已标记: $MSG"

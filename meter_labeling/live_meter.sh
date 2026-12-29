#!/usr/bin/env bash
# 站房仪表（温度表+湿度表+电表）实时测试，打点时单独开一个终端用；不需要 ROS、不动车、不改巡航文件。
# 用法：bash ~/newznzc_ws/meter_labeling/live_meter.sh [--camera /dev/video0]    S 保存，Q 退出
here="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
exec python3 -B "$here/live_meter.py" "$@"

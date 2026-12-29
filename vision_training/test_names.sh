#!/usr/bin/env bash
# 楼名候选模型现场对比：bash ~/newznzc_ws/vision_training/test_names.sh 编号(1-4)
# 1=巡航现在在用  2=新144张(门槛0.6)  3=新144张(门槛0.35)  4=只训A楼(门槛0.35)
# 先关掉其他占用相机的窗口；S 保存当前帧，Q 退出。不需要ROS、不动车。
set -euo pipefail
N=${1:?用法：test_names.sh 1|2|3|4}
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python3 -c "import json;print('候选$N：'+json.load(open('$HERE/name_candidates/$N.json'))['candidate_note'])"
exec python3 -B "$HERE/predict.py" building_fire --model "$HERE/name_candidates/$N.json" --camera "${2:-/dev/video0}"

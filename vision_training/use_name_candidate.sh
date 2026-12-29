#!/usr/bin/env bash
# 把楼名候选设为巡航（mission）使用的模型：bash ~/newznzc_ws/vision_training/use_name_candidate.sh 编号(1-4)
# 每次切换前自动备份当前索引到 previous_latest_building_fire_reader_<时间>.json
set -euo pipefail
N=${1:?用法：use_name_candidate.sh 1|2|3|4}
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$HERE/name_candidates/$N.json" ]] || { echo "没有候选 $N"; exit 1; }
cp "$HERE/latest_building_fire_reader.json" "$HERE/previous_latest_building_fire_reader_$(date +%Y%m%d_%H%M%S).json"
cp "$HERE/name_candidates/$N.json" "$HERE/latest_building_fire_reader.json"
python3 -c "import json;print('巡航楼名已切换为候选$N：'+json.load(open('$HERE/latest_building_fire_reader.json'))['candidate_note'])"

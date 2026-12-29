#!/usr/bin/env bash
# 停车区新增车型：bash capture_parking.sh [起始组号1～6]
set -euo pipefail
parking_capture_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
parking_capture_start="${1:-1}"
if [[ ! "$parking_capture_start" =~ ^[1-6]$ ]]; then
  echo '起始组号必须是1～6。' >&2
  exit 2
fi
parking_capture_groups=(无车背景 新车单独正常 新车单独左倒 新车单独右倒 新车正常与旧车混放 新车倒伏与旧车混放)
for ((parking_capture_index=parking_capture_start-1; parking_capture_index<6; parking_capture_index++)); do
  parking_capture_group="${parking_capture_groups[$parking_capture_index]}"
  read -r -p "[$((parking_capture_index+1))/6] ${parking_capture_group}：摆好后回车开相机；输入 q 结束：" parking_capture_answer || break
  [[ "$parking_capture_answer" == q ]] && break
  python3 -B "$parking_capture_dir/capture_rgb.py" bike_area \
    --camera /dev/video0 \
    --output "$parking_capture_dir/../src/competition/datasets" \
    --scene "新增车型_开发补采_${parking_capture_group}" --count 6 || exit "$?"
done

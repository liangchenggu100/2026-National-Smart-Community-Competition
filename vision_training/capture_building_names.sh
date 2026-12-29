#!/usr/bin/env bash
# 楼名采图（场景名就是楼名，事后不用再一张张对名字）。车停在巡航 building_X 拍照位置（goto-view），采集过程中车不要动。
#
# 现场新楼名（之前没训练过，最多6个）：楼号后面直接写新楼名，"大厦"可写可不写：
#   bash ~/newznzc_ws/vision_training/capture_building_names.sh A 新名一 新名二 新名三
#   新楼名会自动记进 vision_training/building_names_extra.txt，训练时加为新类别。
# 原有24个楼名全部采一遍（强化旧楼名）：
#   bash ~/newznzc_ws/vision_training/capture_building_names.sh A
#   从第几个开始：bash ... capture_building_names.sh A 10
# 每个名字：把名牌贴到楼上 → 回车开相机 → 按 S 存 3 张（存满自动结束）；输入 s 跳过这个名字。
set -uo pipefail
HERE="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
OLD=(天悦 明辉 星河 金茂 华盛 瑞丰 嘉禾 恒安 宏远 华府 云鼎 盛景 锦程 启明 鸿瑞 嘉和 华鑫 锦华 锦绣 华庭 瑞景 金辉 宏泰 云锦)
BUILDING=A
if [[ "${1:-}" =~ ^[ABC]$ ]]; then BUILDING=$1; shift; fi
START=1
NAMES=()
if [[ $# -eq 0 ]]; then
  NAMES=("${OLD[@]}")
elif [[ $# -eq 1 && "$1" =~ ^[0-9]+$ ]]; then
  NAMES=("${OLD[@]}"); START=$1
else
  [[ $# -gt 6 ]] && echo "提示：新楼名超过6个（$#个），照样采集"
  touch "$HERE/building_names_extra.txt"
  for raw in "$@"; do
    name="${raw%大厦}"
    NAMES+=("$name")
    grep -qx "${name}大厦" "$HERE/building_names_extra.txt" || echo "${name}大厦" >> "$HERE/building_names_extra.txt"
  done
  echo "新楼名已记入 $HERE/building_names_extra.txt：$(tr '\n' ' ' < "$HERE/building_names_extra.txt")"
fi
echo "采集楼：${BUILDING}楼（车应停在巡航 building_${BUILDING} 拍照位置，采集中车不要动）"
for ((i = START - 1; i < ${#NAMES[@]}; i++)); do
  name="${NAMES[$i]}大厦"
  read -r -p "[$((i + 1))/${#NAMES[@]}] 把「${name}」名牌贴到${BUILDING}楼上，回车打开相机（s 跳过）：" answer || break
  [[ "$answer" == s ]] && continue
  bash "$HERE/../src/competition/run.sh" capture building_${BUILDING} \
    --camera /dev/video0 --count 3 --scene "楼名采集_巡航视角_${BUILDING}楼_${name}" || {
      echo "相机没打开：先关掉其他占用相机的窗口，再从第$((i + 1))个重来"; break; }
done
echo "采完了。告诉 Claude：${BUILDING}楼楼名采集完成（新楼名会自动加为新类别）。"

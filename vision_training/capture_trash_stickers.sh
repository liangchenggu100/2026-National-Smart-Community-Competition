#!/usr/bin/env bash
# 强化24种垃圾贴纸识别：按提示把每种贴纸贴到桶上拍照，场景名记下"贴纸名_贴在哪个桶"作为真值。
# 车停在巡航垃圾桶拍照位置（goto-view trash），采集中车不要动。
# 用法：bash ~/newznzc_ws/vision_training/capture_trash_stickers.sh [从第几种开始，默认1]
# 每种：贴好后输入贴在哪个桶（1可回收 2有害 3厨余 4其他；直接回车=它本来该进的桶）→ 开相机按 S 存 3 张。
# 输入 s 跳过这种；一次可以四个桶各贴一种，分别按提示走即可。
set -uo pipefail
HERE="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
# 名称:应投放的桶（1可回收 2有害 3厨余 4其他）
ITEMS=(塑料瓶:1 报纸纸张:1 玻璃瓶:1 易拉罐:1 旧衣物:1 纸箱:1
       纽扣电池:2 荧光灯:2 废胶卷:2 油漆:2 药片:2 水银温度计:2
       果核:3 鱼骨:3 菜叶:3 面包:3 茶渣:3 剩饭:3
       烟头:4 用过纸巾:4 破陶瓷:4 贝壳:4 用过的一次性筷子:4 废弃眼镜:4)
BINS=(_ 可回收 有害 厨余 其他)
START=${1:-1}
for ((i = START - 1; i < ${#ITEMS[@]}; i++)); do
  IFS=: read -r name right <<< "${ITEMS[$i]}"
  read -r -p "[$((i + 1))/24] 「${name}」贴在哪个桶？1可回收 2有害 3厨余 4其他（回车=${BINS[$right]}，s 跳过）：" answer || break
  [[ "$answer" == s ]] && continue
  bin=${answer:-$right}
  [[ "$bin" =~ ^[1-4]$ ]] || { echo "  只能输入1～4，这种跳过"; continue; }
  bash "$HERE/../src/competition/run.sh" capture trash --camera /dev/video0 --count 3 \
    --scene "贴纸_${name}_${BINS[$bin]}桶" || {
      echo "相机没打开：先关掉其他占用相机的窗口，再从第$((i + 1))种重来"; break; }
done
echo "采完了。告诉 Claude：垃圾贴纸采集完成（真值已写在场景名里）。"

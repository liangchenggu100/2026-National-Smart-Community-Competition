#!/usr/bin/env bash
# 数显电表相机测试（亮度找屏幕）。bash meter_labeling/live_electric.sh [old|new]
#   old（默认）= 旧读数模型；new = 11-22 候选读数模型。相机编号自动查找，S保存，Q退出。
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CAMERA="$(ls /dev/video* 2>/dev/null | head -1)"
[[ -n "$CAMERA" ]] || { echo '没有找到相机，检查USB'; exit 1; }
case "${1:-old}" in
  old) OCR="$HERE/models/electric_ocr/20261121_140357_b871d51f" ;;
  new) OCR="$HERE/models/electric_ocr/20261122_114419_8ed4302f" ;;
  *) echo '用法：bash meter_labeling/live_electric.sh old 或 new'; exit 2 ;;
esac
echo "读数模型：$(basename "$OCR")"
exec python3 -B "$HERE/read_electric_ocr.py" --camera "$CAMERA" --ocr-model "$OCR"

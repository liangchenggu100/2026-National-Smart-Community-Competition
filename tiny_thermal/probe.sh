#!/usr/bin/env bash
# Tiny-1B 只读探测（来自 使用说明.md 第1步，原样保留；成功时把格式和温度比例写到 config/camera.yaml）
# 只按普通摄像头取流：列出格式、按标准 V4L2 选格式、读 150 帧。不调用厂商 SDK，不发厂商命令，不写相机。
# 用法：bash ~/newznzc_ws/tiny_thermal/probe.sh   （先关掉其他占用红外相机的程序）
export TINY_CAMERA_YAML="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/config/camera.yaml"
set -euo pipefail
export LC_ALL=C
shopt -s nullglob

diag_dir=$(mktemp -d /tmp/tiny1b-diag.XXXXXX)
exec > >(tee "$diag_dir/diagnosis.txt") 2>&1
printf '日志：%s/diagnosis.txt\n' "$diag_dir"

for tool in lsusb v4l2-ctl udevadm python3 timeout; do
  command -v "$tool" >/dev/null || { printf '缺少工具：%s\nRESULT=MISSING_TOOL\n' "$tool"; exit 1; }
done

if ! usb_line=$(lsusb -d 0bda:3901) || [ -z "$usb_line" ]; then
  echo '没找到 0bda:3901，当前 USB 设备如下：'
  lsusb
  echo 'RESULT=USB_NOT_FOUND'
  exit 1
fi
printf '%s\n' "$usb_line"
v4l2-ctl --list-devices || true

device='' mode='' width=256 height=0
for candidate in /dev/video*; do
  props=$(udevadm info -q property -n "$candidate" 2>/dev/null) || continue
  grep -qix 'ID_VENDOR_ID=0bda' <<< "$props" || continue
  grep -qix 'ID_MODEL_ID=3901' <<< "$props" || continue
  printf '\n检查 %s\n' "$candidate"
  formats=$(v4l2-ctl -d "$candidate" --list-formats-ext 2>&1) || { printf '%s\n' "$formats"; continue; }
  printf '%s\n' "$formats"
  has() { awk -v f="$1" -v s="$2" '/^[[:space:]]*\[[0-9]+\]:/ || /Pixel Format:/ { cur=($0 ~ f) }
         cur && $0 ~ ("Size: Discrete " s "([[:space:]]|$)") { ok=1 } END { exit !ok }' <<< "$formats"; }
  if has YUYV 256x384; then device=$candidate mode=split height=384 fourcc=YUYV; break; fi
  if has "Y16 " 256x192; then device=$candidate mode=y16 height=192 fourcc='Y16 '; break; fi
done

if [ -z "$device" ]; then
  echo '没有找到 YUYV 256x384 或 Y16 256x192 模式，请把上面的格式列表发回来。'
  echo 'RESULT=NO_MATCHING_VIDEO_MODE'
  exit 1
fi

by_id=''
for link in /dev/v4l/by-id/*; do [ "$(readlink -f "$link")" = "$device" ] && { by_id=$link; break; }; done
printf '\n使用 %s（%s %dx%d）%s\n' "$device" "$fourcc" "$width" "$height" "${by_id:+，稳定路径 $by_id}"
echo '开始抓取 150 帧（约 6 秒）。前 3 秒对着空房间，后 3 秒把手放到镜头前。'

if ! timeout 30s v4l2-ctl -d "$device" \
  --set-fmt-video=width=$width,height=$height,pixelformat="$fourcc" \
  --get-fmt-video --stream-mmap=4 --stream-count=150 \
  --stream-to="$diag_dir/frames.raw" 2>&1 | tee "$diag_dir/capture.txt"; then
  echo 'RESULT=CAPTURE_FAILED'
  exit 1
fi

PYTHONIOENCODING=utf-8 python3 - "$diag_dir/frames.raw" "$mode" "${by_id:-$device}" <<'TINY1B_PY'
from array import array
from pathlib import Path
import sys

path, mode, device = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
w, h = 256, 192
half = w * h * 2
frame_bytes = half * (2 if mode == 'split' else 1)
size = path.stat().st_size if path.exists() else 0
count, extra = divmod(size, frame_bytes)
print('完整帧数：%d，剩余字节：%d' % (count, extra))
if count < 10 or extra:
    print('RESULT=INCOMPLETE_RAW_FILE')
    sys.exit(1)

def temps(index):
    with path.open('rb') as f:
        f.seek(index * frame_bytes + (half if mode == 'split' else 0))
        t = array('H')
        t.frombytes(f.read(half))
    if sys.byteorder != 'little':
        t.byteswap()
    s = sorted(t)
    return s[0], s[len(s) // 2], s[-1]

def flat(index):
    lo, _, hi = temps(index)
    return lo == hi
live = [i for i in range(count) if not flat(i)]       # 开流后几秒是同值启动帧，跳过
print('有效测温帧：%d / %d（前面是启动帧）' % (len(live), count))
if len(live) < 10:
    print('RESULT=FLAT_TEMPERATURE')
    sys.exit(1)
picks = sorted({live[len(live) // 10], live[len(live) // 4], live[len(live) // 2], live[3 * len(live) // 4], live[-1]})
rows = [(i,) + temps(i) for i in picks]
for scale in (64, 16):
    print('\n按每开尔文 %d 计数换算：' % scale)
    for i, lo, med, hi in rows:
        print('  帧 %3d：最低 %7.2f  中位 %7.2f  最高 %7.2f C' %
              (i, lo / scale - 273.15, med / scale - 273.15, hi / scale - 273.15))

last = rows[-3:]
if all(lo == hi == 0x8000 for _, lo, _, hi in last):
    print('\nRESULT=TEMPERATURE_PLACEHOLDER')
    sys.exit(1)
if all(lo == hi for _, lo, _, hi in last):
    print('\nRESULT=FLAT_TEMPERATURE')
    sys.exit(1)

good = [s for s in (64, 16) if all(-10 < med / s - 273.15 < 50 for _, _, med, _ in rows[1:])]
print()
if len(good) == 1:
    print('RESULT=TEMPERATURE_VARIES')
    print('建议参数：format=%s width=256 height=192 counts_per_kelvin=%d device=%s' % (mode, good[0], device))
    import os, time
    target = os.environ['TINY_CAMERA_YAML']
    with open(target, 'w') as stream:
        stream.write('# probe.sh %s 只读探测写入（主机上的文件，不写相机）\n' % time.strftime('%Y-%m-%d %H:%M'))
        stream.write('probed: true\nformat: %s\nwidth: 256\nheight: 192\ncounts_per_kelvin: %d\n' % (mode, good[0]))
    print('已写入 %s' % target)
else:
    print('RESULT=SCALE_UNCLEAR')
    print('两种比例都不像室温，或者都像。请对照上面两组数字，看哪组和 Hotimage 显示的室温、手温接近。')
TINY1B_PY

#!/usr/bin/env bash
# 站房仪表新样本采集（11-24，相机已调清晰）：温湿度表盘（数显电表正上方）+ 数显电表同一画面。
# 车停在巡航的 meter 观察点、镜头对准仪表，表盘和电表屏幕都要在画面里。
# 每组：回车先打开相机 → 看着画面拨好两根针 → 按 S 存 3 张（自动关闭）→ 再输入三个实际读数（存到该场次 readings.json）。
#   3 张建议：当前位置一张；键盘 a/d 点一下让车头左偏一点一张；右偏一点一张（模拟比赛停车误差）。
# 用法：bash ~/newznzc_ws/meter_labeling/capture_meter_dial.sh [从第几组开始，默认1]
# 某组调不到目标值没关系，输入实际读数即可；跳过某组输入 s。Ctrl+C 中途退出，下次从第几组接着采。
set -uo pipefail
# 组名:目标温度:目标湿度。标定组覆盖量程；留测组不参与训练，只用来验收。
METER_GROUPS=(标定:-30:60 标定:-20:100 标定:-10:24 标定:0:88 标定:10:0 标定:20:38 标定:30:76
        标定:40:12 标定:50:50 标定:15:45 标定:25:55 标定:35:65
        留测:-25:8 留测:-5:32 留测:22.5:63 留测:45:96)
MODE=全景
# 11-24 晚：巡航停车点视角采样（先 run.sh goto-view meter 把车开到巡航拍照位置）：bash capture_meter_dial.sh 停车点 [从第几组]
if [[ "${1:-}" == 停车点 ]]; then
  MODE=停车点
  shift
  METER_GROUPS=(停车点标定:-30:0 停车点标定:-15:20 停车点标定:0:40 停车点标定:10:60 停车点标定:20:80
                停车点标定:30:100 停车点标定:40:30 停车点标定:50:70
                停车点留测:-20:90 停车点留测:5:50 停车点留测:35:10
                停车点偏移标定:-25:50 停车点偏移标定:-5:10 停车点偏移标定:15:90 停车点偏移标定:25:30
                停车点偏移标定:45:60 停车点偏移留测:-10:70 停车点偏移留测:30:40 停车点偏移留测:48:95)
fi
START=${1:-1}
ROOT=/home/mowen/newznzc_ws/src/competition/datasets/06_站房仪表/仪表全景
for ((i = START - 1; i < ${#METER_GROUPS[@]}; i++)); do
  IFS=: read -r phase temperature humidity <<< "${METER_GROUPS[$i]}"
  echo
  echo "[$((i + 1))/${#METER_GROUPS[@]}] ${phase}：把温度针拨到约 ${temperature}℃、湿度针拨到约 ${humidity}%RH"
  read -r -p "  回车打开相机（s 跳过本组）：" answer || break
  [[ "$answer" == s ]] && continue
  if [[ "$phase" == 停车点偏移* ]]; then
    echo "  ★ 偏移组（模拟巡航停车误差）：先在键盘终端点一下 a 或 d（或 w/s 点一下），每组换一种，车头偏几度/位置差几厘米即可，空格停稳"
    echo "  相机窗口打开后：拨好针后点一下窗口按 S 存 3 张，存满自动关闭"
  elif [[ "$MODE" == 停车点 ]]; then
    echo "  相机窗口打开后：车不要动（保持巡航停车的位置和朝向），拨好针后点一下窗口按 S 存 3 张，存满自动关闭"
  else
    echo "  相机窗口打开后：看着画面拨针/对准，点一下窗口按 S 存 3 张（正对、左偏一点、右偏一点），存满自动关闭"
  fi
  bash /home/mowen/newznzc_ws/src/competition/run.sh capture meter --camera /dev/video0 --count 3 \
    --scene "仪表_${phase}_第$((i + 1))组_${temperature}C_${humidity}RH" || { echo "  相机没打开：先关掉其他占用相机的窗口（人偶/楼宇/车牌预览），再从第$((i + 1))组重来"; break; }
  session=$(ls -td "$ROOT"/*/ | head -1)
  echo "  拍好了。现在输入照片里的实际读数："
  read -r -p "  表盘温度℃（直接回车=${temperature}）：" actual_temp || break
  read -r -p "  表盘湿度%RH（直接回车=${humidity}）：" actual_rh || break
  read -r -p "  数显电表读数（如 268.4；屏幕不亮/看不清输入 x）：" electric || break
  printf '{"phase": "%s", "group": %d, "temperature_c": "%s", "humidity_rh": "%s", "electric": "%s"}\n' \
    "$phase" "$((i + 1))" "${actual_temp:-$temperature}" "${actual_rh:-$humidity}" "${electric:-x}" > "${session}readings.json"
  echo "  已记录：${session}readings.json"
done
echo
echo "采完了。照片在 src/competition/datasets/06_站房仪表/仪表全景/<场次>/images/，每个场次的 readings.json 记着读数。告诉 Claude：仪表采集完成。"

#!/usr/bin/env bash
# 巡航与独立视觉工具共用入口，巡航不加载识别或比赛主控。
set -eo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WS="$(cd -- "$HERE/../.." && pwd)"
LATEST_JSON="$WS/other/maps/latest.json"

usage() {
    cat <<'EOF'
用法：bash /home/mowen/newznzc_ws/src/competition/run.sh <命令> [参数]
  base [init_start:=false]
                    终端1：底盘+雷达+IMU+EKF+地图+AMCL+RViz；只开一份
  mapping [rviz:=false]
                    终端1：底盘+雷达+IMU+EKF+建图+RViz；先退出base
  save-map          停车后另开终端保存新地图；自动备份旧图索引/路线，起点待重定位
  fix-point [英文点名 | --list]
                    只重教个别点：停稳后输入英文点名（如 plate2）并确认；--list 只列点名
  align-map [--apply]
                    新图对齐到旧图坐标，检查旧路线点能否沿用；--apply 才切换 latest.json
  keyboard [--speed 0.35 --turn 0.5 --steer 0.17]
                    终端2：w/s前后、a/d原地转、u/o前进微转、空格停车
  teach <路线.yaml> [--new]
                    终端3：默认续记；--new重教，首次保存前自动备份旧路线
  result-view [轮次目录]
                    另开终端：实时显示最新识别结果图（红绿灯变色/禁行牌/后台识别），终端同步打印
  referee-test [hello|test 图片]
                    裁判系统连通测试：hello 只发自检；test 再发一条示例车牌结果（会上大屏，先问裁判）
  camera-check [--camera /dev/videoN]
                    只读检查RGB/红外节点、权限及占用PID，不打开设备、不启动ROS
  light-sign-test   车停着：开相机实时判红绿灯和禁行牌，终端输出+结果窗口，S保存（不动车）
  goto-view [任务名] 车在起点：按路线1开到该任务观察点（默认meter）、转到拍照方向后停住，给现场采样用
  reteach           11-24从头重教路线1的27个点（每点只按回车），记完 q 保存
  finish-teach [新教点.yaml]
                    11-24重教后：生成路线1/路线2任务路线、dry-run检查、切换为当前路线
  view-teach [任务路线.yaml]
                    车停在识别点、键盘转到相机对准目标，输入任务名记录观察偏角（自动备份）
  mission [路线.yaml] [--mute] [--camera /dev/videoN] [--force-route 1|2] [--slow-cross-cm 2]
                    禁行牌处有牌走路线1、无牌转入路线2（routes/route_2_fused_20261123_tasks.yaml）
                    整轮比赛：巡航+到点拍照识别(task_worker)+红绿灯+最后比赛格式汇总；默认路线1重教任务版
  cruise [路线.yaml] [--task-stops] [--dry-run]
                    本次方案：最高0.42m/s、原地1.25rad/s、低速纠偏、转后停稳复核、pause=0
                    默认 routes/route_1.yaml；回车后开始，Ctrl+C停车
                    --task-stops 按观察方向转头，每项空等1秒；不打开相机/识别
  run <路线> [--speed V] [--turn W] [--low-speed-steer] [--slow-cross-cm 4] [--pause S] [--dry-run]
                    自选参数跑路线，保留原来的默认值
  show <路线>       仅在RViz显示路线，不动车
  init              车已在保存起点时，设置AMCL初始定位，不动车
  speed --axis x|w --speed V --distance D
                    地面测速；w的距离单位为度
  gyro-calib        陀螺仪比例校准：a或d原地转约5圈，再2D Pose Estimate对齐，写config/imu_scale.yaml
  rot-record        原地转录包（静止5秒→a或d转5圈→静止5秒→Ctrl+C）
  rebuild-tasks <新原始点> <旧_tasks> <新_tasks>
                    重教27点后沿用旧任务定义生成新任务路线（不覆盖已有文件）
  relocalize        车停着：在当前定位附近重新撒粒子并让 AMCL 按雷达重新匹配，打印修正量（不动车）
  rot-check [包]    不写包名=最新一次录包；离线分析：雷达首尾匹配的真实转角、陀螺仪比例、停车后定位误差、雷达时间差
  test [路线.yaml]  导航、教点、观察动作、转后复核、地图存盘和测速统计离线检查，不启动ROS

  capture <任务名> [--scene 说明]  原图保存到本工作区 datasets；capture --list-tasks 查看分类
  people-label <场次目录>         人偶鼠标标注
  people-local <操作>             指定人偶模型预览/回放，默认模型用 people_training/preview_people.sh
  sign-check <图片或目录>         指示牌离线回放
  sign-live                       指示牌相机预览
  trash-local <操作>              旧四贴纸模型回放，现用桶盖模型用 vision_training/run.sh
  light-calib <灯编号>             灯箱相机区域标定
视觉工具无需启动底盘；巡航不会调用视觉工具。
EOF
}

ACTION="${1:-help}"
[[ $# -gt 0 ]] && shift
case "$ACTION" in
    help|-h|--help) usage; exit 0 ;;
    capture) exec python3 -B "$HERE/scripts/capture_dataset.py" "$@" ;;
    people-label) exec python3 -B "$HERE/scripts/people_label.py" "$@" ;;
    people-local) exec python3 -B "$HERE/scripts/people_local.py" "$@" ;;
    sign-check) exec python3 -B "$HERE/scripts/sign_detector.py" "$@" ;;
    sign-live) exec python3 -B "$HERE/scripts/sign_live.py" "$@" ;;
    trash-local) exec python3 -B "$HERE/scripts/trash_local.py" "$@" ;;
    light-calib) exec python3 -B "$HERE/scripts/light_calib.py" "$@" ;;
    camera-check) exec python3 -B "$HERE/scripts/camera_preflight.py" "$@" ;;
    referee-test) exec python3 -B "$HERE/scripts/referee_client.py" "${@:-hello}" ;;
    test)
        python3 -B "$HERE/test/test_camera_preflight.py"
        python3 -B "$HERE/test/test_district_broadcast.py"
        python3 -B "$HERE/test/test_people_columns.py"
        python3 -B "$HERE/test/test_referee.py" 2>&1 | grep -v "RuntimeWarning\|return f(\*args\|ResourceWarning"; [[ ${PIPESTATUS[0]} -eq 0 ]] || exit 1
        python3 -B "$HERE/test/test_omni_core.py" "$@"
        python2 -B "$HERE/test/test_omni_core.py" "$@"
        python2 -B "$HERE/test/test_teach_route.py"
        python3 -B "$HERE/test/test_teach_route.py"
        python2 -B "$HERE/test/test_turn_verify.py"
        python3 -B "$HERE/test/test_turn_verify.py"
        python2 -B "$HERE/test/test_cruise_tasks.py"
        python3 -B "$HERE/test/test_cruise_tasks.py"
        python2 -B "$HERE/test/test_save_cruise_map.py"
        python3 -B "$HERE/test/test_save_cruise_map.py"
        python2 -B "$HERE/test/test_gyro_calib.py"
        python3 -B "$HERE/test/test_gyro_calib.py"
        python2 -B "$HERE/test/test_rot_check.py"
        python2 -B "$HERE/test/test_relocalize.py"
        python3 -B "$HERE/test/test_rebuild_tasks.py"
        python2 -B "$HERE/test/test_task_recognition.py"
        python2 -B "$HERE/test/test_mission_lights.py"
        python2 -B "$HERE/test/test_view_teach.py"
        python2 -B "$HERE/test/test_sign_check.py"
        python2 -B "$HERE/test/test_route_branch.py"
        python2 -B "$HERE/test/test_fix_point.py"
        python2 -B "$HERE/test/test_side_recover.py"
        python3 -B "$HERE/test/test_rot_check.py"
        exec python3 -B "$HERE/test/test_speed_stats.py"
        ;;
    base|mapping|save-map|init|keyboard|teach|reteach|goto-view|run|cruise|speed|show|gyro-calib|rot-record|rot-check|relocalize|rebuild-tasks|finish-teach|mission|view-teach|result-view|light-sign-test|compare-standalone|align-map|fix-point) ;;
    *) usage >&2; exit 2 ;;
esac

case "$ACTION" in
    base|mapping)
        python3 -B "$HERE/scripts/camera_preflight.py" --advisory
        ;;
    mission|run|cruise)
        CAMERA_CHECK_REQUIRED=false
        [[ "$ACTION" == mission ]] && CAMERA_CHECK_REQUIRED=true
        for option in "$@"; do
            [[ "$option" == --recognize ]] && CAMERA_CHECK_REQUIRED=true
        done
        if "$CAMERA_CHECK_REQUIRED"; then
            python3 -B "$HERE/scripts/camera_preflight.py" --mission-args "$@"
        fi
        ;;
esac

source /opt/ros/melodic/setup.bash --extend
source "$WS/devel/setup.bash" --extend
export ROS_PACKAGE_PATH="$WS/src:${ROS_PACKAGE_PATH:-}"
cd "$WS"

case "$ACTION" in
    base|mapping)
        for device in /dev/carserial /dev/imu /dev/ttyACM0; do
            if [[ ! -r "$device" || ! -w "$device" ]]; then
                printf '设备不存在或无读写权限：%s（底盘/IMU/雷达 USB 是否插好？）\n' "$device" >&2
                exit 1
            fi
        done
        if [[ "$(readlink -f /dev/carserial)" == "$(readlink -f /dev/imu)" ]]; then
            printf '底盘和 IMU 指向同一设备，请检查 USB 映射。\n' >&2
            exit 1
        fi
        if BASE_NODES="$(timeout 3s rosnode list 2>/dev/null)"; then
            if [[ "$BASE_NODES" =~ (^|$'\n')/(cmd_vel_listener|vel_raw_pub|amcl|move_base|ekf_debug|map_server|slam_gmapping)($|$'\n') ]]; then
                printf '底盘或定位已在运行，请先在原窗口退出，避免启动两份。\n' >&2
                exit 1
            fi
        fi
        if [[ "$ACTION" == mapping ]]; then
            printf '启动建图：保持此窗口；另开键盘在地面慢行，停车后另开终端执行save-map。\n'
            exec roslaunch competition mapping.launch "$@"
        fi
        MAP_YAML="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["map_yaml"])' "$LATEST_JSON")"
        if [[ ! -r "$MAP_YAML" ]]; then
            printf '地图文件不可读：%s\n' "$MAP_YAML" >&2
            exit 1
        fi
        printf '地图：%s\n启动后在 RViz 核对激光与地图贴合；不贴合时用 2D Pose Estimate 对齐。\n' "$MAP_YAML"
        exec roslaunch competition base.launch "map_yaml:=$MAP_YAML" "latest_json:=$LATEST_JSON" "$@"
        ;;
    save-map)
        exec python2 -B "$HERE/scripts/save_cruise_map.py" "$@"
        ;;
    init)
        exec python2 -B "$HERE/scripts/set_start_pose.py" "_latest_json:=$LATEST_JSON"
        ;;
    keyboard)
        exec python3 -B "$HERE/scripts/keyboard_control.py" "$@"
        ;;
    teach)
        exec python2 -B "$HERE/scripts/omni_teach.py" "$@"
        ;;
    goto-view)
        # 11-24：车从起点按当前路线1开到某任务观察点并转到观察方向后停住（不拍照），给现场采样用
        TASK="${1:-meter}"
        exec python2 -B "$HERE/scripts/omni_run.py" "$(python3 "$HERE/scripts/route_paths.py" 1)" \
            --speed 0.42 --turn 1.25 --low-speed-steer --settle-turns --pause 0 --task-stops --stop-at-view "$TASK"
        ;;
    reteach)
        # 11-24 从头重教路线1（27点，模板 route_1_template_20261124_tasks.yaml）；不用输入长路径
        exec python2 -B "$HERE/scripts/omni_teach.py" "$HERE/routes/route_1_reteach_20261124.yaml" --new
        ;;
    show)
        exec python2 -B "$HERE/scripts/omni_run.py" "$@" --show
        ;;
    run)
        exec python2 -B "$HERE/scripts/omni_run.py" "$@"
        ;;
    fix-point)
        exec python2 -B "$HERE/scripts/fix_point.py" "$@"
        ;;
    align-map)
        exec python3 -B "$HERE/scripts/align_map.py" "$@"
        ;;
    compare-standalone)
        exec python3 -B "$HERE/scripts/compare_standalone.py" "$@"
        ;;
    result-view)
        exec python3 -B "$HERE/scripts/result_view.py" "$@"
        ;;
    light-sign-test)
        exec python2 -B "$HERE/scripts/light_sign_test.py" "$@"
        ;;
    view-teach)
        exec python2 -B "$HERE/scripts/view_teach.py" "$@"
        ;;
    mission)
        # 整轮比赛：巡航 + 到点拍照识别 + 红绿灯 + 汇总。默认路线1（11-20重教任务版）
        # 当前路线由 routes/current_routes.json 决定（finish-teach 重教后写入），没有则用 11-20/11-23 版
        CRUISE_ROUTE="$(python3 "$HERE/scripts/route_paths.py" 1)"
        ROUTE_2_FILE="$(python3 "$HERE/scripts/route_paths.py" 2)"
        if [[ $# -gt 0 && "$1" != -* ]]; then
            CRUISE_ROUTE="$1"
            shift
        fi
        ROUTE_2_ARGS=()
        [[ -f "$ROUTE_2_FILE" ]] && ROUTE_2_ARGS=(--route-2 "$ROUTE_2_FILE")
        # 11-27 裁判系统自检（只发队名，不计时；没配置/连不上只提示，不拦巡航）
        python3 -B "$HERE/scripts/referee_client.py" hello || true
        exec python2 -B "$HERE/scripts/omni_run.py" "$CRUISE_ROUTE" \
            --speed 0.42 --turn 1.25 --low-speed-steer --slow-cross-cm 2 --settle-turns --pause 0 --recognize "${ROUTE_2_ARGS[@]}" "$@"
        ;;
    cruise)
        CRUISE_ROUTE="$HERE/routes/route_1.yaml"
        if [[ $# -gt 0 && "$1" != -* ]]; then
            CRUISE_ROUTE="$1"
            shift
        fi
        exec python2 -B "$HERE/scripts/omni_run.py" "$CRUISE_ROUTE" \
            --speed 0.42 --turn 1.25 --low-speed-steer --settle-turns --pause 0 "$@"
        ;;
    speed)
        exec python2 -B "$HERE/scripts/speed_test.py" "$@"
        ;;
    gyro-calib)
        exec python2 -B "$HERE/scripts/gyro_calib.py" "$@"
        ;;
    rot-record)
        BAG="$HERE/logs/$(date +%Y%m%d_%H%M%S)_rot.bag"
        printf '录制到 %s\n静止5秒 → 只按a或d原地转约5圈 → 静止5秒 → Ctrl+C；然后直接 run.sh rot-check（自动分析最新一包）\n' "$BAG"
        exec rosbag record -O "$BAG" /scan /odom /wit/imu /wit/imu_scaled /tf /tf_static
        ;;
    finish-teach)
        # 11-24 重教完成后：新教点 → 路线1任务路线 → 路线2 → 检查 → 切换为当前路线
        RAW="${1:-$HERE/routes/route_1_reteach_20261124.yaml}"
        OUT1="$HERE/routes/route_1_reteach_20261124_tasks.yaml"
        OUT2="$HERE/routes/route_2_fused_20261124_tasks.yaml"
        [[ -f "$RAW" ]] || { echo "没有新教点文件 $RAW（先 teach ... --new 记点并 q 保存）"; exit 1; }
        if [[ -f "$OUT1" ]]; then
            mkdir -p "$HERE/routes/backup"
            mv "$OUT1" "$HERE/routes/backup/$(basename "$OUT1" .yaml)_before_finish_$(date +%Y%m%d_%H%M%S).yaml"
        fi
        python3 -B "$HERE/scripts/rebuild_tasks.py" "$RAW" "$HERE/routes/route_1_template_20261124_tasks.yaml" "$OUT1" || exit 1
        python3 -B "$HERE/scripts/build_route2.py" --route1 "$OUT1" --output "$OUT2" || exit 1
        CHECK="$(python2 -B "$HERE/scripts/omni_run.py" "$OUT1" --route-2 "$OUT2" --recognize --dry-run 2>&1)" || {
            echo "$CHECK" | tail -20; echo "路线检查未通过，未切换（旧路线仍在用）"; exit 1; }
        echo "$CHECK" | tail -22
        printf '{"route_1": "%s", "route_2": "%s"}\n' "$(basename "$OUT1")" "$(basename "$OUT2")" > "$HERE/routes/current_routes.json"
        echo "已切换当前路线：$OUT1 + $OUT2（mission / fix-point / view-teach / align-map 都用新路线）"
        exit 0
        ;;
    rebuild-tasks)
        exec python3 -B "$HERE/scripts/rebuild_tasks.py" "$@"
        ;;
    relocalize)
        exec python2 -B "$HERE/scripts/relocalize_check.py" "$@"
        ;;
    rot-check)
        BAG="${1:-}"
        if [[ -z "$BAG" ]]; then
            BAG="$(ls -t "$HERE"/logs/*_rot.bag 2>/dev/null | head -1)"   # 不写文件名 = 最新一次 rot-record
            printf '分析最新录包：%s\n' "$BAG"
        elif [[ "$BAG" != /* ]]; then
            BAG="$OLDPWD/$BAG"   # 上面 cd 到了工作空间，相对路径按调用目录解析
        fi
        exec python2 -B "$HERE/scripts/rot_check.py" "$BAG"
        ;;
esac

#!/usr/bin/env bash
# Use an ASCII alias for ROS 1 / Python 2 after the project moved to Desktop.
set -eo pipefail

CAPTURE_PROJECT="/home/mowen/桌面/newznzc_ws"
CAPTURE_ACTION="${1:-keyboard}"
[[ $# -eq 0 ]] || shift

case "$CAPTURE_ACTION" in
    base|keyboard) ;;
    *) printf '用法：bash %s base|keyboard [键盘参数]\n' "$0" >&2; exit 2 ;;
esac

if [[ ! -f "$CAPTURE_PROJECT/src/competition/run.sh" ]]; then
    printf '找不到工程：%s\n' "$CAPTURE_PROJECT" >&2
    exit 1
fi

CAPTURE_ALIAS_DIR="$(mktemp -d /tmp/competition_keyboard.XXXXXXXX)"
trap 'unlink -- "$CAPTURE_ALIAS_DIR/workspace"; rmdir -- "$CAPTURE_ALIAS_DIR"' EXIT
ln -s -- "$CAPTURE_PROJECT" "$CAPTURE_ALIAS_DIR/workspace"
CAPTURE_WS="$CAPTURE_ALIAS_DIR/workspace"

source /opt/ros/melodic/setup.bash --extend
source "$CAPTURE_WS/devel/setup.bash" --extend
export ROS_PACKAGE_PATH="$CAPTURE_WS/src:${ROS_PACKAGE_PATH:-}"

if [[ "$CAPTURE_ACTION" == base ]]; then
    for CAPTURE_DEVICE in /dev/carserial /dev/imu /dev/ttyACM0; do
        if [[ ! -r "$CAPTURE_DEVICE" || ! -w "$CAPTURE_DEVICE" ]]; then
            printf '设备不存在或无读写权限：%s；请检查小车供电和 USB 连接。\n' "$CAPTURE_DEVICE" >&2
            exit 1
        fi
    done
    if [[ "$(readlink -f /dev/carserial)" == "$(readlink -f /dev/imu)" ]]; then
        printf '底盘和 IMU 映射到了同一设备，请先检查 USB 映射。\n' >&2
        exit 1
    fi
    if CAPTURE_NODES="$(timeout 3s rosnode list 2>/dev/null)"; then
        if [[ "$CAPTURE_NODES" =~ (^|$'\n')/(cmd_vel_listener|vel_raw_pub|pubv|imu|lslidar_driver_node|odometry_publisher|move_base)($|$'\n') ]]; then
            printf '底盘或导航节点已运行，请保留原底盘窗口并直接启动键盘控制。\n' >&2
            exit 1
        fi
    fi
    printf '启动底盘、雷达、IMU 和原始里程计；保持此终端打开。\n'
    roslaunch "$CAPTURE_WS/other/debug_robot.launch" "$@"
else
    python3 -B "$CAPTURE_WS/src/competition/scripts/keyboard_control.py" --speed 0.15 --turn 0.5 "$@"
fi

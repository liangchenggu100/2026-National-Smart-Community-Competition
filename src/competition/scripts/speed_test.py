#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""底盘测速：按给定速度走一段，比较指令速度和 /odom 实测速度，并给出响应延迟。

    bash src/competition/run.sh speed --axis x --speed 0.25 --distance 1.0   # 前进
    bash src/competition/run.sh speed --axis y --speed 0.20 --distance 0.5   # 左移（负速度右移）
    bash src/competition/run.sh speed --axis w --speed 0.8  --distance 180   # 左转（度）
跑完后用卷尺量实际距离，与打印的里程计距离对比。前方有障碍（<15cm）自动停。
"""
from __future__ import division, print_function

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import omni_core as core  # noqa: E402


def crossing_lags(samples, column, level):
    """指令和实测分别越过 level 的时刻之差：(起步滞后, 停车滞后)，测不到为 None。"""
    def first(col, rising, after=0.0):
        for row in samples:
            if row[0] >= after and (row[col] >= level if rising else row[col] < level):
                return row[0]
        return None
    up_cmd = first(1, True)
    up_meas = first(column, True) if up_cmd is not None else None
    down_cmd = first(1, False, (up_cmd or 0) + 0.2) if up_cmd is not None else None
    down_meas = first(column, False, max(down_cmd or 0, up_meas or 0)) if down_cmd and up_meas else None
    rise = None if up_meas is None else round(up_meas - up_cmd, 2)
    fall = None if down_meas is None else round(down_meas - down_cmd, 2)
    return rise, fall


def fmt(value):
    return '测不到' if value is None else '%.2fs' % value


def held_speed_stats(samples, column, target):
    """Describe the longest full-command interval, without assuming steady speed.

    Samples are direction-normalized by record(). Include startup in the mean
    explicitly, and report peak/tail separately so a short test cannot imply
    the controller needs a larger speed command.
    """
    intervals, current = [], []
    for row in samples:
        if abs(row[1] - target) < 1e-3:
            current.append(row)
        elif current:
            intervals.append(current)
            current = []
    if current:
        intervals.append(current)
    if not intervals:
        return None
    held = max(intervals, key=lambda interval: interval[-1][0] - interval[0][0])
    duration = held[-1][0] - held[0][0]
    tail = [row[column] for row in held if row[0] >= held[-1][0] - .5]
    return {'start_s': held[0][0], 'end_s': held[-1][0],
            'duration_s': round(duration, 3),
            'mean_including_startup': sum(row[column] for row in held) / len(held),
            'peak': max(row[column] for row in held),
            'tail_0_5s_mean': sum(tail) / len(tail) if duration >= .5 else None,
            'steady_state_confirmed': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--axis', choices=['x', 'y', 'w'], default='x')
    parser.add_argument('--speed', type=float, default=0.20)
    parser.add_argument('--distance', type=float, default=1.0, help='米；w 轴为度')
    parser.add_argument('--accel', type=float, default=0.3)
    args = parser.parse_args()
    limit = 1.5 if args.axis == 'w' else 0.45
    if not 0 < abs(args.speed) <= limit:
        sys.exit('速度超出范围')

    import rospy
    from nav_msgs.msg import Odometry
    from omni_ros import OmniDriver
    rospy.init_node('omni_speed_test', disable_signals=True)
    driver = OmniDriver()
    state = {}

    def on_odom(msg):
        p, q, t = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
        yaw = 2 * math.atan2(q.z, q.w)
        state['odom'] = (time.time(), p.x, p.y, yaw, t.linear.x, t.linear.y, t.angular.z)

    rospy.Subscriber('/odom', Odometry, on_odom, queue_size=5)
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import Imu
    state['raw'], state['imu'] = (0.0, 0.0, 0.0), 0.0
    rospy.Subscriber('/vel_raw', Twist, lambda m: state.__setitem__(
        'raw', (m.linear.x, m.linear.y, m.angular.z)), queue_size=5)
    rospy.Subscriber('/wit/imu', Imu, lambda m: state.__setitem__('imu', m.angular_velocity.z), queue_size=5)
    end = time.time() + 5
    while 'odom' not in state or time.time() - driver.scan_time > 0.5:
        if time.time() > end:
            sys.exit('没有 /odom 或 /scan')
        time.sleep(0.1)
    time.sleep(0.5)
    driver.check_exclusive()
    goal = abs(args.distance) if args.axis != 'w' else math.radians(abs(args.distance))
    direction = 1.0 if args.speed > 0 else -1.0
    raw_input('%s 轴 %.2f%s，目标 %.2f%s。确认周围空间足够后按回车开始，Ctrl+C 停车' % (  # noqa: F821
        args.axis, args.speed, 'rad/s' if args.axis == 'w' else 'm/s', args.distance,
        '°' if args.axis == 'w' else 'm'))

    _, x0, y0, yaw0 = state['odom'][:4]
    prev_yaw, turned = yaw0, 0.0
    t0 = time.time()
    command, samples = 0.0, []
    axis_index = {'x': 0, 'y': 1, 'w': 2}[args.axis]

    def record(now, cmd_value, vx, vy, wz, progress):
        measured = (vx, vy, wz)[axis_index] * direction
        raw = state['raw'][axis_index] * direction
        samples.append((round(now - t0, 3), round(cmd_value, 4), round(measured, 4),
                        None if progress is None else round(progress, 4), round(raw, 4),
                        round(state['imu'] * direction, 4)))
    accel = args.accel * (3 if args.axis == 'w' else 1)
    try:
        while True:
            now = time.time()
            stamp, x, y, yaw, vx, vy, wz = state['odom']
            if now - stamp > 0.3:
                print('odom 超时，停车')
                break
            turned += core.wrap(yaw - prev_yaw)
            prev_yaw = yaw
            c, s = math.cos(yaw0), math.sin(yaw0)
            dx, dy = x - x0, y - y0
            progress = {'x': c * dx + s * dy, 'y': -s * dx + c * dy, 'w': turned}[args.axis] * direction
            remaining = goal - progress
            if remaining <= 0.002:
                break
            target = min(abs(args.speed), math.sqrt(2 * accel * 0.8 * max(remaining, 0)) + 0.03)
            command = min(target, command + accel * 0.05) if target > command else target
            cmd = (command * direction if args.axis == 'x' else 0.0,
                   command * direction if args.axis == 'y' else 0.0,
                   command * direction if args.axis == 'w' else 0.0)
            hit = core.blocking_point(driver.scan_points, cmd[0], cmd[1])
            if hit is not None:
                print('障碍 (%.2f, %.2f)，停车' % hit)
                break
            driver.publish(*cmd)
            record(now, command, vx, vy, wz, progress)
            time.sleep(0.05)
        # 停车后继续记录 1.5s，用于测停车滞后
        end = time.time() + 1.5
        while time.time() < end:
            driver.publish(0.0, 0.0, 0.0)
            now = time.time()
            stamp, x, y, yaw, vx, vy, wz = state['odom']
            record(now, 0.0, vx, vy, wz, None)
            time.sleep(0.05)
    finally:
        driver.stop()
    time.sleep(0.3)
    _, x, y, yaw = state['odom'][:4]
    total = math.hypot(x - x0, y - y0)
    unit = 'rad/s' if args.axis == 'w' else 'm/s'
    speed_stats = {'vel_raw': held_speed_stats(samples, 4, abs(args.speed)),
                   'odom': held_speed_stats(samples, 2, abs(args.speed))}
    print('\n==== 结果 ====')
    print('里程计：位移 %.3fm，转角 %.1f°，用时 %.1fs' % (total, math.degrees(turned), time.time() - t0))
    if speed_stats['odom']:
        stats = speed_stats['odom']
        print('目标指令保持段 %.2fs（含起步过程，未确认稳态）：指令 %.3f %s' % (
            stats['duration_s'], abs(args.speed), unit))
        print('  里程计均值 %.3f、峰值 %.3f %s；此均值不能用于调整速度比例。' % (
            stats['mean_including_startup'], stats['peak'], unit))
        if stats['tail_0_5s_mean'] is not None:
            print('  保持段末尾0.5秒均值 %.3f %s（仅描述本次末段，不代表已稳定）。' % (
                stats['tail_0_5s_mean'], unit))
    print('滞后（指令与实测越过同一速度的时间差）：')
    names = [('底盘原始回传 /vel_raw', 4), ('EKF 输出 /odom', 2)]
    if args.axis == 'w':
        names.append(('IMU 陀螺仪（车身真实转动）', 5))
    lags = {}
    for name, column in names:
        rise, _ = crossing_lags(samples, column, abs(args.speed) * 0.5)
        _, decel = crossing_lags(samples, column, abs(args.speed) * 0.9)
        _, stop = crossing_lags(samples, column, abs(args.speed) * 0.1)
        lags[name] = {'start_from_rest': rise, 'decel': decel, 'stop': stop}
        print('  %-26s 静止起步 %s  行驶中减速 %s  停到接近零 %s' % (name, fmt(rise), fmt(decel), fmt(stop)))
    decel = lags['EKF 输出 /odom']['decel']
    if decel is not None:
        print('本次减速阈值响应约 %.2fs；单次短距离结果不直接覆盖导航 --latency。' % decel)
    print('起步数据为速度反馈越过阈值的响应时间；需对照实体车起步，不能直接判定为通信延迟。')
    print('请用卷尺/量角器测实际值，与上面的里程计数值对比，记到 TEAM_PROGRESS.md。')
    log_dir = os.environ.get('COMPETITION_LOG_DIR') or os.path.join(HERE, '..', 'logs')
    if not os.path.isdir(log_dir):
        os.makedirs(log_dir)
    path = os.path.join(log_dir, time.strftime('%Y%m%d_%H%M%S') + '_speed_%s.json' % args.axis)
    with open(path, 'w') as stream:
        json.dump({'args': vars(args), 'odom_distance': total, 'odom_turn_deg': math.degrees(turned),
                   'lags': lags,
                   'speed_stats': speed_stats,
                   'columns': ['t', 'command', 'odom', 'progress', 'vel_raw', 'imu_wz'],
                   'samples': samples}, stream)
    print('记录：' + os.path.abspath(path))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n已中断')
    except RuntimeError as exc:
        sys.exit('错误：%s' % exc)

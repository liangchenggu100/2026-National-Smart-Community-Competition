#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Keyboard control of /cmd_vel with live /vel_raw display (Python 3.6+)."""

import argparse
import math
import os
import select
import signal
import sys
import termios
import threading
import time
import tty


ZERO = (0.0, 0.0, 0.0)
MOVES = {
    'w': (1, 0, 0), 's': (-1, 0, 0),
    'a': (0, 0, 1), 'd': (0, 0, -1),
    # Drivers convert between ROS (+Y left) and the controller's lateral sign.
    'q': (0, 1, 0), 'e': (0, -1, 0),
}
ARROWS = {'\x1b[A': 'w', '\x1b[B': 's', '\x1b[D': 'a', '\x1b[C': 'd',
          '\x1bOA': 'w', '\x1bOB': 's', '\x1bOD': 'a', '\x1bOC': 'd'}


class KeyboardControl:
    def __init__(self, speed=0.15, turn=0.5, timeout=0.6):
        self.speed, self.turn, self.timeout = speed, turn, timeout
        self.direction = ZERO
        self.last_press = float('-inf')
        self.last_key = '停止'

    def stop(self):
        self.direction = ZERO
        self.last_press = float('-inf')
        self.last_key = '停止'

    def handle(self, key, now):
        if key in ('\x03', '\x04'):
            self.stop()
            return False
        if key in MOVES:
            self.direction = MOVES[key]
            self.last_press = now
            self.last_key = key
        elif key in ('+', '='):
            self.speed = min(0.5, self.speed * 1.2)
            self.turn = min(1.5, self.turn * 1.2)
        elif key in ('-', '_'):
            self.speed = max(0.03, self.speed / 1.2)
            self.turn = max(0.10, self.turn / 1.2)
        else:
            self.stop()
        return True

    def command(self, now):
        if now - self.last_press >= self.timeout:
            self.stop()
        x, y, z = self.direction
        return x * self.speed, y * self.speed, z * self.turn


class KeyDecoder:
    """Consume complete escape sequences, including arrows split across reads."""
    def __init__(self):
        self.escape = ''

    def feed(self, text):
        keys = []
        for char in text:
            if self.escape:
                self.escape += char
                if len(self.escape) == 2:
                    if char not in '[O':
                        self.escape = ''
                        keys.append('stop')
                elif '@' <= char <= '~':
                    keys.append(ARROWS.get(self.escape, 'stop'))
                    self.escape = ''
            elif char == '\x1b':
                self.escape = char
                keys.append('stop')
            else:
                keys.append(char.lower())
        return keys


class KeyboardTerminal:
    def __init__(self, fd):
        self.fd = fd
        self.decoder = KeyDecoder()
        self.escape_time = 0.0

    def __enter__(self):
        self.settings = termios.tcgetattr(self.fd)
        try:
            tty.setcbreak(self.fd)
        except BaseException:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.settings)
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.settings)

    def read(self, timeout):
        if self.decoder.escape and time.monotonic() - self.escape_time > 0.1:
            self.decoder.escape = ''
        ready, _, _ = select.select([self.fd], [], [], timeout)
        if not ready:
            return []
        data = os.read(self.fd, 1024)
        if not data:
            raise EOFError('键盘输入已断开')
        keys = self.decoder.feed(data.decode('ascii', errors='ignore'))
        if self.decoder.escape:
            self.escape_time = time.monotonic()
        return keys


def send_stop(publish, sleep=time.sleep):
    """Repeat stop commands even if an individual send fails."""
    errors = []
    for _ in range(10):
        try:
            publish(ZERO)
        except Exception as exc:
            errors.append(str(exc))
        sleep(0.05)
    if errors:
        raise RuntimeError('零速发送异常，请检查车辆是否实际停下：' + errors[-1])


def create_ros_io():
    import rosgraph
    import rospy
    from geometry_msgs.msg import Twist

    rospy.init_node('base_keyboard_test', anonymous=True, disable_signals=True)
    publishers, _, _ = rosgraph.Master(rospy.get_name()).getSystemState()
    others = dict(publishers).get('/cmd_vel', [])
    if others:
        raise RuntimeError('/cmd_vel 已有控制程序，请先退出它们：' + ', '.join(others))

    feedback = [None]
    lock = threading.Lock()

    def callback(msg):
        with lock:
            feedback[0] = (time.monotonic(), msg.linear.x, msg.linear.y, msg.angular.z)

    subscriber = rospy.Subscriber('/vel_raw', Twist, callback, queue_size=1)
    publisher = rospy.Publisher('/cmd_vel', Twist, queue_size=1, latch=False)

    def publish(command):
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = command
        publisher.publish(msg)

    def describe_feedback():
        with lock:
            sample = feedback[0]
        if sample is None:
            return '反馈: 尚未收到 /vel_raw（检查 pubv.py）'
        age = time.monotonic() - sample[0]
        values = '反馈: x={:+.3f} y={:+.3f} z={:+.3f}'.format(*sample[1:])
        if age > 1.0:
            values += '（已 {:.1f}s 未更新）'.format(age)
        return values

    # Retain the subscriber for the lifetime of this returned IO object.
    return publish, publisher.get_num_connections, describe_feedback, rospy.is_shutdown, subscriber


def run(args):
    if not sys.stdin.isatty():
        raise RuntimeError('请在交互终端直接运行，不能使用管道或后台输入')
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda signum, frame: stopped.set())

    if args.dry_run:
        publish = lambda command: None
        connections = lambda: 1
        feedback = lambda: '离线演示：未连接 ROS，不向车辆发送命令'
        shutdown = lambda: False
        subscriber = None
    else:
        publish, connections, feedback, shutdown, subscriber = create_ros_io()

    control = KeyboardControl(args.speed, args.turn, args.key_timeout)
    print('底盘键盘测试  w/↑前进  s/↓后退  a/←左转  d/→右转  q左移  e右移')
    print('空格 / x / Esc 停止  +/- 调速  Ctrl+C 退出并发送零速')
    print('线速度 {:.2f} m/s；角速度 {:.2f} rad/s；最后一次方向键后 {:.2f}s 自动零速。'.format(
        args.speed, args.turn, args.key_timeout))
    print('按住方向键持续运动；终端依赖键盘重复事件。状态行同时显示指令和反馈。')
    if args.dry_run:
        print('当前为 --dry-run，不会移动车辆。')

    next_display = 0.0
    try:
        with KeyboardTerminal(sys.stdin.fileno()) as keyboard:
            while not stopped.is_set() and not shutdown():
                for key in keyboard.read(0.05):
                    if not control.handle(key, time.monotonic()):
                        stopped.set()
                if stopped.is_set() or shutdown():
                    break
                count = connections()
                if count == 0:
                    control.stop()
                command = control.command(time.monotonic())
                publish(command)
                if time.monotonic() >= next_display:
                    hint = '' if count else ' | 无底盘订阅连接，检查 newt.py'
                    line = ('键 {} | 线速 {:.2f} 转速 {:.2f} | '
                            '指令: x={:+.3f} y={:+.3f} z={:+.3f} | {}{}').format(
                        control.last_key, control.speed, control.turn,
                        *command, feedback(), hint)
                    sys.stdout.write('\r\033[K' + line)
                    sys.stdout.flush()
                    next_display = time.monotonic() + 0.2
    finally:
        control.stop()
        try:
            send_stop(publish)
        finally:
            if subscriber is not None:
                subscriber.unregister()
            print('\n键盘测试结束，已尝试重复发送零速。请确认车辆实际停稳。')


def bounded_float(low, high):
    def convert(value):
        number = float(value)
        if not math.isfinite(number) or not low <= number <= high:
            raise argparse.ArgumentTypeError('应为 {} 到 {} 之间的数值'.format(low, high))
        return number
    return convert


def main():
    parser = argparse.ArgumentParser(description='底盘键盘控制：发布 /cmd_vel，显示 /vel_raw。')
    parser.add_argument('--speed', type=bounded_float(0.03, 0.5), default=0.15,
                        help='初始线速度，m/s，默认 0.15')
    parser.add_argument('--turn', type=bounded_float(0.10, 1.5), default=0.5,
                        help='初始角速度，rad/s，默认 0.5')
    parser.add_argument('--key-timeout', type=bounded_float(0.1, 1.0), default=0.6,
                        help='无方向键输入后的自动零速时间，秒，默认 0.6')
    parser.add_argument('--dry-run', action='store_true', help='离线键盘演示，不连接 ROS 或车辆')
    args = parser.parse_args()
    try:
        run(args)
    except (Exception, KeyboardInterrupt) as exc:
        print('\n键盘测试退出：' + str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

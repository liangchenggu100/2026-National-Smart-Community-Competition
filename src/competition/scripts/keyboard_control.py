#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""沿用原键盘控制，增加 u/o 前进同时左/右微转，用于地面排查纠偏轮速。

    bash src/competition/run.sh keyboard --speed 0.14 --steer 0.17
原键盘工具 other/test_base_keyboard.py 保持不变。
"""

import argparse
import os
import sys

WS = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(WS, 'other'))
import test_base_keyboard as base


class KeyboardControl(base.KeyboardControl):
    def __init__(self, speed=0.15, turn=0.5, timeout=0.6, steer=0.17):
        super().__init__(speed, turn, timeout)
        self.steer = steer

    def handle(self, key, now):
        if key in ('u', 'o'):
            self.direction = (1, 0, 1 if key == 'u' else -1)
            self.last_press = now
            self.last_key = key
            return True
        return super().handle(key, now)

    def command(self, now):
        command = super().command(now)
        if self.last_key in ('u', 'o'):
            return command[0], 0.0, self.steer if self.last_key == 'u' else -self.steer
        return command


def run(args):
    print('组合测试键：u 前进+左微转，o 前进+右微转；微转 {:.3f} rad/s。'.format(args.steer))
    print('w 纯前进作对照；空格停车。+/- 仍调线速和原地转速，组合微转值保持不变。')
    # 复用原工具的终端、ROS独占检查、失联零速与退出停车；只替换按键到速度的映射。
    original = base.KeyboardControl
    base.KeyboardControl = lambda speed, turn, timeout: KeyboardControl(speed, turn, timeout, args.steer)
    try:
        return base.run(args)
    finally:
        base.KeyboardControl = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speed', type=base.bounded_float(0.03, 0.5), default=0.15,
                        help='前进/后退速度，m/s，默认0.15')
    parser.add_argument('--turn', type=base.bounded_float(0.10, 1.5), default=0.5,
                        help='a/d原地转速，rad/s，默认0.5')
    parser.add_argument('--steer', type=base.bounded_float(0.0, 0.25), default=0.17,
                        help='u/o前进时叠加的微转角速度，rad/s，默认0.17')
    parser.add_argument('--key-timeout', type=base.bounded_float(0.1, 1.0), default=0.6)
    parser.add_argument('--dry-run', action='store_true', help='只演示指令，不连接ROS或车辆')
    args = parser.parse_args()
    try:
        run(args)
    except (Exception, KeyboardInterrupt) as exc:
        print('\n键盘测试退出：' + str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""车停着时测试"停稳重定位"：在当前定位附近重新撒粒子，再请求 AMCL 用雷达原地匹配 8 次，打印修正量。
不发运动指令。用法：原地转几圈让激光偏开，停稳后 run.sh relocalize，看 RViz 激光是否贴回地图。"""
from __future__ import print_function

import math
import sys
import time

import rospy

import omni_core as core
from omni_ros import OmniDriver


def main():
    rospy.init_node('relocalize_check', anonymous=True, disable_signals=True)
    driver = OmniDriver(control=False)
    driver.relocalize_on_stop = True
    time.sleep(1.0)
    before = driver.pose()
    if before is None:
        print('没有 map→base_footprint 定位，先启动 run.sh base。')
        return 1
    driver.reseed()
    for _ in range(8):
        time.sleep(0.12)
        driver.relocalize()
    time.sleep(0.4)
    after = driver.pose()
    print('重定位修正：位置 %.1fcm，朝向 %.2f°（请求匹配 %d 次）' % (
        math.hypot(after[0] - before[0], after[1] - before[1]) * 100,
        math.degrees(core.wrap(after[2] - before[2])), driver.relocalize_calls))
    return 0


if __name__ == '__main__':
    sys.exit(main())

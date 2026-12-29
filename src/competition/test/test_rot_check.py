# -*- coding: utf-8 -*-
"""原地转分析与雷达时间修正的纯计算检查；不启动ROS。"""
from __future__ import division, print_function

import math
import os
import sys
import types
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
for name in ('rospy', 'sensor_msgs', 'sensor_msgs.msg'):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules['sensor_msgs.msg'].LaserScan = object
import rot_check
import scan_delay


def room(rotation, shift=(0.0, 0.0)):
    """矩形房间加一个柱子，从车上看到的点（车转 rotation、平移 shift）。"""
    pts = []
    for x in np.linspace(-2, 3, 120):
        pts += [(x, -1.5), (x, 2.0)]
    for y in np.linspace(-1.5, 2.0, 90):
        pts += [(-2, y), (3, y)]
    pts += [(1 + 0.1 * math.cos(a), 0.8 + 0.1 * math.sin(a)) for a in np.linspace(0, 6.28, 30)]
    p = np.array(pts) - shift
    c, s = math.cos(rotation), math.sin(rotation)
    return p.dot(np.array([[c, -s], [s, c]]))


class RotCheckTests(unittest.TestCase):
    def test_icp_recovers_small_rotation(self):
        ref = room(0)
        cur = room(math.radians(-7), (0.05, 0.01))
        r = rot_check.match(ref, cur)
        self.assertAlmostEqual(math.degrees(r[0]), -7, delta=0.3)
        self.assertLess(r[3], 0.01)

    def test_scan_delay_config(self):
        self.assertAlmostEqual(scan_delay.load_delay(scan_delay.CONFIG), 0.14)
        self.assertEqual(scan_delay.load_delay('/nonexistent.yaml'), 0.0)


if __name__ == '__main__':
    unittest.main()

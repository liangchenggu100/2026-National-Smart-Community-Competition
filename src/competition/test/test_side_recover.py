# -*- coding: utf-8 -*-
"""侧前方贴边被逼停后：后退、路线向另一侧让开、继续走完；正前方障碍不让开。仿真车+假雷达，不启动ROS。"""
from __future__ import division, print_function
import math
import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'scripts'), HERE]
import omni_core as core

STUBS = ['rospy', 'tf', 'geometry_msgs', 'geometry_msgs.msg', 'nav_msgs', 'nav_msgs.msg', 'sensor_msgs',
         'sensor_msgs.msg', 'std_msgs', 'std_msgs.msg', 'visualization_msgs', 'visualization_msgs.msg', 'std_srvs',
         'std_srvs.srv']


def import_omni_ros():
    for name in STUBS:
        sys.modules.setdefault(name, types.ModuleType(name))
    rospy = sys.modules['rospy']
    rospy.is_shutdown = lambda: False
    rospy.logwarn = lambda *a: None
    for module_name, names in [('geometry_msgs.msg', ['PoseStamped', 'PoseWithCovarianceStamped', 'Twist']),
                               ('nav_msgs.msg', ['Odometry', 'Path']), ('sensor_msgs.msg', ['LaserScan']),
                               ('visualization_msgs.msg', ['Marker', 'MarkerArray']), ('std_srvs.srv', ['Empty'])]:
        for name in names:
            setattr(sys.modules[module_name], name, type(name, (object,), {}))
    sys.modules['std_msgs.msg'].String = lambda text: text
    sys.modules.pop('omni_ros', None)
    import omni_ros
    return omni_ros


class Sink(object):
    def publish(self, _):
        pass


class SimCar(object):
    """理想底盘：按发出的速度积分；雷达点为车体坐标下的木板点。"""

    def __init__(self, omni_ros, board, start):
        import threading
        self.driver = omni_ros.OmniDriver.__new__(omni_ros.OmniDriver)
        d = self.driver
        d.params, d.rate, d.lock = core.DriveParams(), 50.0, threading.Lock()
        d.state_pub = Sink()
        d.relocalize_on_stop = False
        self.x, self.y, self.th = start
        self.board = board
        self.cmd = (0.0, 0.0, 0.0)
        self.clock = [0.0]
        omni_ros.time.time = lambda: self.clock[0]
        omni_ros.time.sleep = self.sleep
        d.pose = lambda: (self.x, self.y, self.th)
        d.health = lambda: None
        d.stop = lambda *a: self.set_cmd(0, 0, 0)
        d.publish = self.set_cmd
        self.update_scan()

    def set_cmd(self, vx, vy, wz):
        self.cmd = (vx, vy, wz)

    def sleep(self, dt):
        vx, vy, wz = self.cmd
        self.x += (vx * math.cos(self.th) - vy * math.sin(self.th)) * dt
        self.y += (vx * math.sin(self.th) + vy * math.cos(self.th)) * dt
        self.th += wz * dt
        self.clock[0] += dt
        self.update_scan()

    def update_scan(self):
        c, s = math.cos(self.th), math.sin(self.th)
        self.driver.scan_points = [((bx - self.x) * c + (by - self.y) * s, -(bx - self.x) * s + (by - self.y) * c)
                                   for bx, by in self.board]

    def min_side_gap(self):
        c, s = math.cos(self.th), math.sin(self.th)
        best = 9
        for bx, by in self.board:
            px, py = (bx - self.x) * c + (by - self.y) * s, -(bx - self.x) * s + (by - self.y) * c
            if core.FOOTPRINT[0] <= px <= core.FOOTPRINT[1]:
                best = min(best, -core.FOOTPRINT[2] - (-py) if py < 0 else py - core.FOOTPRINT[3])
        return best


class SideRecoverTests(unittest.TestCase):
    def setUp(self):
        import time
        self.omni_ros = import_omni_ros()
        self.saved = (time.time, time.sleep)

    def tearDown(self):
        import time
        time.time, time.sleep = self.saved

    def test_board_edge_one_cm_outside_right_side(self):
        # 11-24 实况：车沿 +x 直行，木板在右侧，离车身右侧 1cm，木板从 x=0.6 开始
        # 11-24 第11段实车被这种平行贴边逼停；改为余量只加在前进方向后，平行贴边直接通过，不停车
        board = [(0.6 + 0.02 * i, -0.17) for i in range(40)]
        car = SimCar(self.omni_ros, board, (0.0, 0.0, 0.0))
        result = car.driver.drive([core.Waypoint(1.6, 0.0, None, True)], timeout=60, record=[])
        self.assertTrue(result['ok'], result)
        self.assertFalse(result.get('recoveries'))
        self.assertEqual(result['blocked_s'], 0)

    def test_point_just_behind_tail_does_not_block_forward(self):
        # 11-24 第一次被挡的点在车尾后 1cm、右后方 (-0.14,-0.11)：前进不该被它拦
        self.assertIsNone(core.blocking_point([(-0.14, -0.11)], 0.15, 0.0))
        self.assertIsNotNone(core.blocking_point([(-0.14, -0.11)], -0.12, 0.0))   # 倒车仍要拦

    def test_board_converging_into_path_backs_off_and_shifts(self):
        # 木板斜着伸进路线右侧（真会蹭到）：被挡→后退→路线向左让开→走完
        board = [(0.6 + 0.02 * i, -0.19 + 0.003 * i) for i in range(30)]
        car = SimCar(self.omni_ros, board, (0.0, 0.0, 0.0))
        result = car.driver.drive([core.Waypoint(1.6, 0.0, None, True)], timeout=60, record=[])
        self.assertTrue(result['ok'], result)
        self.assertGreaterEqual(len(result.get('recoveries', [])), 1)
        self.assertGreater(result['recoveries'][0]['backed_m'], 0.05)
        self.assertGreater(car.y, 0.03)
        self.assertLess(result['blocked_s'], 8)

    def test_obstacle_straight_ahead_is_not_bypassed(self):
        board = [(0.6, -0.05 + 0.02 * i) for i in range(6)]
        car = SimCar(self.omni_ros, board, (0.0, 0.0, 0.0))
        result = car.driver.drive([core.Waypoint(1.6, 0.0, None, True)], timeout=60, record=[])
        self.assertFalse(result['ok'])
        self.assertIn('前方障碍', result['reason'])
        self.assertFalse(result.get('recoveries'))

    def test_shift_is_limited(self):
        tracker = core.RouteTracker((0, 0), [core.Waypoint(1, 0, None, True)])
        tracker.phase = 'drive'
        self.assertAlmostEqual(tracker.shift_lateral(0.05), 0.05)
        self.assertAlmostEqual(tracker.shift_lateral(0.05), 0.03)
        self.assertEqual(tracker.shift_lateral(0.05), 0.0)
        self.assertAlmostEqual(tracker.nodes[1][1], 0.08)


if __name__ == '__main__':
    unittest.main()

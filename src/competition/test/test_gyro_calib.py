# -*- coding: utf-8 -*-
"""陀螺仪比例校准的纯计算检查；不启动ROS。"""
from __future__ import division, print_function

import math
import os
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
for name in ('rospy', 'sensor_msgs', 'sensor_msgs.msg'):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules['sensor_msgs.msg'].Imu = object
import gyro_calib
import imu_scale


class GyroCalibTests(unittest.TestCase):
    def test_user_report_ccw_five_turns_laser_15deg_clockwise(self):
        imu = math.radians(1800 - 15)          # IMU 少算 15°
        factor = gyro_calib.scale_factor(0.3, 0.3 + math.radians(1800), imu)
        self.assertAlmostEqual(factor, 1800 / 1785.0, places=6)

    def test_clockwise_and_full_turn_ambiguity(self):
        imu = -math.radians(1790)
        rotation = gyro_calib.true_rotation(1.0, 1.0 - math.radians(1800), imu)
        self.assertAlmostEqual(math.degrees(rotation), -1800, places=6)
        self.assertGreater(gyro_calib.scale_factor(1.0, 1.0 - math.radians(1800), imu), 1.0)

    def test_short_rotation_rejected(self):
        with self.assertRaises(ValueError):
            gyro_calib.scale_factor(0, 0.1, math.radians(90))

    def test_config_update_keeps_other_direction_and_comments(self):
        text = '# 注释\nccw: 1.0\ncw: 1.0\n'
        out = gyro_calib.update_config(text, 'cw', 1.0071)
        self.assertEqual(out, '# 注释\nccw: 1.0\ncw: 1.0071\n')
        path = tempfile.mktemp(suffix='.yaml')
        with open(path, 'w') as stream:
            stream.write(gyro_calib.update_config(out, 'ccw', 1.0084))
        self.assertEqual(imu_scale.load_scale(path), (1.0084, 1.0071))
        os.remove(path)

    def test_relay_scales_by_direction_and_defaults_to_identity(self):
        self.assertEqual(imu_scale.scaled_wz(1.0, 1.01, 0.99), 1.01)
        self.assertEqual(imu_scale.scaled_wz(-1.0, 1.01, 0.99), -0.99)
        self.assertEqual(imu_scale.load_scale('/nonexistent.yaml'), (1.0, 1.0))
        ccw, cw = imu_scale.load_scale(imu_scale.CONFIG)
        self.assertTrue(1.0 <= ccw < 1.02 and 1.0 <= cw < 1.02)

    def test_odom_yaw_tracker_unwraps_five_turns(self):
        tracker = gyro_calib.YawTracker()
        tracker.add(0.0)
        tracker.start()
        for i in range(1, 1801):
            tracker.add(gyro_calib.wrap(math.radians(i)))
        self.assertAlmostEqual(math.degrees(tracker.stop()), 1800, places=6)

    def test_integrator(self):
        integ = gyro_calib.Integrator()
        integ.add(0.0, 1.0)
        integ.start()
        for i in range(1, 101):
            integ.add(i * 0.01, 1.0)
        self.assertAlmostEqual(integ.stop(), 1.0, places=6)


if __name__ == '__main__':
    unittest.main()

# -*- coding: utf-8 -*-
"""纯离线转后复核：实车角度复现、延迟失配、失败停车；不启动ROS。"""
from __future__ import division, print_function

import math
import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'scripts'), HERE]
import omni_core as core
from test_omni_core import SimRobot


def parameters():
    return core.DriveParams(max_speed=0.35, rotate_speed=1.25, slow_speed=0.35,
                           drive_wz_per_v=0.17 / 0.35, drive_wz_offset=0,
                           steer_predict_motion=True, settle_turns=True)


class TurnVerificationTests(unittest.TestCase):
    def tracker(self, heading=math.pi / 2, turn_fallback_tolerance=None):
        return core.RouteTracker((0, 0), [core.Waypoint(1, 0),
                                 core.Waypoint(1 + math.cos(heading), math.sin(heading), heading, True)],
                                 parameters(), turn_fallback_tolerance=turn_fallback_tolerance)

    def test_reported_15_degree_residual_requires_another_rotation(self):
        target = math.radians(177.71)
        tracker = self.tracker(target)
        tracker._begin_rotate(target, 'next', (1, 0, math.radians(90.2)))
        tracker._rotation_cut((1, 0, math.radians(146.6)))
        self.assertEqual(tracker.phase, 'turn_verify')
        tracker.turning = True
        for angle in (151, 156, 161.9):
            out = tracker._turn_verify((1, 0, math.radians(angle)), 0.1)
            self.assertEqual(out[:3], (0, 0, 0))
            self.assertEqual(tracker.seg, 0)
        tracker.turning = tracker.moving = False
        for _ in range(5):
            out = tracker._turn_verify((1, 0, math.radians(161.9)), 0.05)
            if tracker.phase == 'rotate':
                break
        self.assertEqual(out[:3], (0, 0, 0))
        self.assertEqual(tracker.phase, 'rotate')
        self.assertEqual(tracker.seg, 0)
        self.assertEqual(tracker.turn_corrections, 1)

    def test_correct_heading_must_also_be_stationary(self):
        tracker = self.tracker()
        pose = (1, 0, math.pi / 2)
        tracker._begin_rotate(math.pi / 2, 'next', (1, 0, 0))
        tracker._rotation_cut(pose)
        tracker.turning = True
        for _ in range(10):
            self.assertEqual(tracker._turn_verify(pose, 0.05)[:3], (0, 0, 0))
        self.assertEqual(tracker.phase, 'turn_verify')
        tracker.turning = tracker.moving = False
        for _ in range(5):
            out = tracker._turn_verify(pose, 0.05)
            if tracker.phase == 'drive':
                break
        self.assertEqual(out[:3], (0, 0, 0))
        self.assertEqual(tracker.phase, 'drive')
        self.assertEqual(tracker.seg, 1)

    def test_never_quiet_rotation_has_a_bounded_wait(self):
        tracker = self.tracker(turn_fallback_tolerance=math.radians(10))
        tracker._begin_rotate(math.pi / 2, 'next', (1, 0, 0))
        pose = (1, 0, math.radians(93.7))
        tracker._rotation_cut(pose)
        tracker.turn_corrections = tracker.p.turn_correction_limit
        tracker.turning = True
        with self.assertRaises(core.AlignmentError):
            for _ in range(150):
                out = tracker._turn_verify(pose, 0.05)
                self.assertEqual(out[:3], (0, 0, 0))
        self.assertEqual(tracker.seg, 0)
        self.assertIsNone(tracker.accepted_turn_error)

    def test_observation_fallback_only_after_two_corrections(self):
        # 11-29：未给观察容差时也按 turn_continue_tolerance=8° 接受（实车 3.0～3.7° 补转用完曾停车）
        for error, limit, expected in ((-3.7, 10, True), (9.0, 10, True), (10.0, 10, True),
                                       (3.7, None, True), (-7.9, None, True), (8.1, None, False),
                                       (10.01, 10, False)):
            tracker = self.tracker(turn_fallback_tolerance=math.radians(limit) if limit else None)
            pose = (1, 0, math.radians(90 - error))
            tracker._begin_rotate(math.pi / 2, 'done', (1, 0, 0))
            for correction in (1, 2):
                tracker._rotation_cut(pose)
                self.assertEqual(tracker._turn_verify(pose, tracker.p.settle_time), (0, 0, 0, False))
                self.assertEqual(tracker.phase, 'rotate')
                self.assertEqual(tracker.turn_corrections, correction)
                self.assertIsNone(tracker.accepted_turn_error)
            tracker._rotation_cut(pose)
            if expected:
                self.assertEqual(tracker._turn_verify(pose, tracker.p.settle_time), (0, 0, 0, True))
                self.assertAlmostEqual(math.degrees(tracker.accepted_turn_error), error)
            else:
                with self.assertRaises(core.AlignmentError):
                    tracker._turn_verify(pose, tracker.p.settle_time)
                self.assertEqual(tracker.phase, 'turn_verify')
                self.assertIsNone(tracker.accepted_turn_error)
            self.assertEqual(tracker.turn_corrections, 2)

    def test_accepted_departure_only_skips_start_rotation_within_limit_and_forward(self):
        for error, tolerance, reverse, starts in ((9, None, False, False), (9, 10, False, True),
                                                   (10, 10, False, True), (10.01, 10, False, False),
                                                   (9, 10, True, False)):
            target = core.Waypoint(1, 0, reverse=reverse)
            tolerance = math.radians(tolerance) if tolerance is not None else None
            tracker = core.RouteTracker((0, 0), [target], parameters(), departure_yaw_tolerance=tolerance)
            pose = (0, 0, math.radians(error) + (math.pi if reverse else 0.0))
            command = tracker.step(pose, 0.05)
            self.assertEqual(tracker.phase, 'drive' if starts else 'rotate')
            self.assertEqual(command[0] > 0, starts)

    def test_continuous_half_turn_keeps_its_direction_across_yaw_wrap(self):
        for direction in (-1, 1):
            tracker = self.tracker()
            start = (1, 0, math.radians(-2 * direction))
            tracker._begin_rotate(math.pi, 'done', start, turn_direction=direction)
            for angle in (-2, 1, 89, 165, 178):
                pose = (1, 0, math.radians(angle * direction))
                self.assertGreater(tracker._rotate(pose, 0.05)[2] * direction, 0)
                tracker.turning = True
            pose = (1, 0, math.radians(-178.5 * direction))
            self.assertEqual(tracker._rotate(pose, 0.05)[:3], (0, 0, 0))
            self.assertEqual(tracker.phase, 'turn_verify')
            tracker.turning = False
            for _ in range(5):
                tracker._turn_verify(pose, 0.05)
                if tracker.phase == 'done':
                    break
            self.assertEqual(tracker.phase, 'done')

    def test_continuous_half_turn_rejects_an_unexpected_long_arc(self):
        tracker = self.tracker()
        with self.assertRaises(core.AlignmentError):
            tracker._begin_rotate(math.pi, 'done', (1, 0, math.radians(-70)), turn_direction=1)

    def simulate_corner(self, delay, side=1, seed=1):
        p = parameters()
        yaw = side * math.pi / 2
        robot = SimRobot(0, 0, 0, delay=delay, noise=0.0015, seed=seed, start_kick_deg=0)
        tracker = core.RouteTracker((0, 0), [core.Waypoint(1.5, 0),
                                   core.Waypoint(1.5, side * 1.5, yaw, True)], p)
        entries, rates = [], []
        previous = tracker.phase
        last_command = (0, 0, 0)
        for _ in range(1800):
            pose = robot.pose()
            try:
                out = tracker.step(pose, 0.05)
            except core.AlignmentError:
                self.assertEqual(last_command, (0, 0, 0))
                raise
            if out[2] and tracker.phase == 'rotate':
                rates.append(abs(out[2]))
            if previous == 'turn_verify' and tracker.phase == 'drive':
                error = abs(core.wrap(tracker._heading(tracker.seg) - pose[2]))
                self.assertLessEqual(error, p.turn_yaw_tolerance + 1e-9)
                self.assertFalse(tracker.moving)
                self.assertFalse(tracker.turning)
                self.assertEqual(out[:3], (0, 0, 0))
                entries.append(tracker.turn_corrections)
            previous = tracker.phase
            if out[3]:
                self.assertTrue(entries)
                self.assertLessEqual(abs(core.wrap(yaw - robot.yaw)), p.turn_yaw_tolerance)
                self.assertGreaterEqual(min(rates), p.rotate_min - 1e-9)
                self.assertLessEqual(max(rates), p.rotate_speed + 1e-9)
                self.assertLess(min(rates), max(rates))
                return entries
            last_command = out[:3]
            robot.step(out[:3], 0.05)
        self.fail('corner simulation timed out')

    def test_left_and_right_delay_mismatch_verify_before_forward(self):
        for delay in (0.2, 0.4):
            for side in (-1, 1):
                for seed in (1, 2):
                    entries = self.simulate_corner(delay, side, seed)
                    if delay == 0.2:
                        self.assertGreaterEqual(entries[0], 1)

    def test_unresolved_angle_stops_before_driving_next_segment(self):
        with self.assertRaises(core.AlignmentError):
            self.simulate_corner(0.6)

    def test_driver_keeps_failure_reason_and_calls_stop(self):
        # Import just the driver class against in-memory message/API stubs; no ROS master or sockets.
        module_names = ['rospy', 'tf', 'geometry_msgs', 'geometry_msgs.msg', 'nav_msgs',
                        'nav_msgs.msg', 'sensor_msgs', 'sensor_msgs.msg', 'std_msgs',
                        'std_msgs.msg', 'visualization_msgs', 'visualization_msgs.msg']
        previous = {name: sys.modules.get(name) for name in module_names + ['omni_ros']}
        for name in module_names:
            sys.modules[name] = types.ModuleType(name)
        sys.modules['rospy'].is_shutdown = lambda: False
        for module_name, names in [('geometry_msgs.msg', ['PoseStamped', 'PoseWithCovarianceStamped', 'Twist']),
                                  ('nav_msgs.msg', ['Odometry', 'Path']),
                                  ('sensor_msgs.msg', ['LaserScan']),
                                  ('visualization_msgs.msg', ['Marker', 'MarkerArray'])]:
            for name in names:
                setattr(sys.modules[module_name], name, type(name, (object,), {}))
        sys.modules['std_msgs.msg'].String = lambda text: text
        sys.modules.pop('omni_ros', None)
        old_tracker = core.RouteTracker

        class FailingTracker(object):
            phase, seg, rotate_target, turn_corrections = 'turn_verify', 0, math.pi / 2, 2

            def __init__(self, *_args, **_kwargs):
                pass

            def step(self, *_):
                raise core.AlignmentError('alignment failed after two corrections')

            def errors(self, _):
                return 0.02, math.radians(10)

        class Sink(object):
            def publish(self, _):
                pass

        try:
            import omni_ros
            core.RouteTracker = FailingTracker
            driver = omni_ros.OmniDriver.__new__(omni_ros.OmniDriver)
            driver.params, driver.rate = parameters(), 20.0
            driver.pose = lambda: (0, 0, 0)
            driver.health = lambda: None
            stopped = []
            driver.stop = lambda: stopped.append(True)
            driver.state_pub = Sink()
            result = driver.drive([core.Waypoint(1, 0)], timeout=1, record=[])
            self.assertFalse(result['ok'])
            self.assertIn('alignment failed', result['reason'])
            self.assertEqual(result['phase'], 'turn_verify')
            self.assertEqual(result['turn_corrections'], 2)
            self.assertEqual(stopped, [True])
        finally:
            core.RouteTracker = old_tracker
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module


if __name__ == '__main__':
    unittest.main()

# -*- coding: utf-8 -*-
"""观察动作离线检查：近邻任务、转向顺序、逐项等待、故障与完整路线；不启动ROS。"""
from __future__ import division, print_function

import copy
import json
import math
import os
import shutil
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'scripts'), HERE]
import omni_core as core
import cruise_tasks as tasks
from test_omni_core import SimRobot, segment_distance

ROUTE = os.path.join(HERE, 'fixtures', 'task_stops_route_1.yaml')
CURRENT_ROUTE_1 = os.path.join(HERE, '..', 'routes', 'route_1_reteach_20261120_tasks.yaml')
CURRENT_ROUTE_2 = os.path.join(HERE, '..', 'routes', 'route_2_fused_20261123_tasks.yaml')


def parameters():
    return core.DriveParams(max_speed=0.35, rotate_speed=1.25, slow_speed=0.35,
                           drive_wz_per_v=0.17 / 0.35, drive_wz_offset=0,
                           steer_predict_motion=True, settle_turns=True)


class SimDriver(object):
    def __init__(self, first, polyline, seed):
        self.params = parameters()
        self.robot = SimRobot(first.x + 0.02, first.y - 0.015, first.yaw + 0.03, seed=seed)
        self.elapsed, self.max_cross = 0.0, 0.0
        self.polyline = polyline
        self.waits, self.turns = [], []

    def tick(self, command):
        self.robot.step(command, 0.05)
        self.elapsed += 0.05
        self.max_cross = max(self.max_cross, min(segment_distance(
            self.robot.x, self.robot.y, a, b) for a, b in zip(self.polyline, self.polyline[1:])))

    def stop(self):
        for _ in range(3):
            self.tick((0, 0, 0))

    def pose(self):
        return self.robot.pose()

    def follow(self, tracker, record):
        started = self.elapsed
        try:
            for _ in range(2400):
                command = tracker.step(self.robot.pose(), 0.05)
                if command[3]:
                    return {'ok': True, 'elapsed': self.elapsed - started}
                assert command[1] == 0
                record.append(command[:3])
                self.tick(command[:3])
            raise AssertionError('simulation timed out in %s' % tracker.phase)
        finally:
            self.stop()

    def drive(self, points, record):
        pose = self.robot.pose()
        return self.follow(core.RouteTracker(pose[:2], points, self.params, start_yaw=pose[2]), record)

    def turn_to(self, yaw, record, turn_direction=None, turn_fallback_tolerance=None):
        pose = self.robot.pose()
        tracker = core.RouteTracker(pose[:2], [core.Waypoint(pose[0], pose[1], yaw, True)],
                                    self.params, start_yaw=pose[2], turn_fallback_tolerance=turn_fallback_tolerance)
        tracker._begin_rotate(yaw, 'done', pose, turn_direction=turn_direction)
        result = self.follow(tracker, record)
        assert all(command[0] == command[1] == 0 for command in record)
        limit = self.params.turn_yaw_tolerance if tracker.accepted_turn_error is None else turn_fallback_tolerance
        assert abs(core.wrap(yaw - self.robot.yaw)) <= limit
        self.turns.append(yaw)
        return result

    def hold(self, seconds, record):
        started = self.elapsed
        for _ in range(int(round(seconds / 0.05))):
            record.append((0, 0, 0))
            self.tick((0, 0, 0))
        self.waits.append(self.elapsed - started)
        return {'ok': True, 'elapsed': self.elapsed - started}


class TaskPlanTests(unittest.TestCase):
    def setUp(self):
        self.original = core.load_route(ROUTE)
        self.plan = tasks.build_plan(self.original)

    def test_all_tasks_survive_nearby_point_grouping_and_inputs_unchanged(self):
        before = copy.deepcopy([p.to_dict() for p in self.original])
        plan = tasks.build_plan(self.original)
        self.assertEqual(before, [p.to_dict() for p in self.original])
        self.assertEqual((len(plan.points), len(plan.legs), plan.wait_count), (23, 16, 19))
        ids = [stop['point_ids'] for stop in plan.stops]
        self.assertIn([8, 9, 10], ids)
        self.assertIn([15, 16], ids)
        self.assertIn([18, 19], ids)
        observed = [a['point_id'] for stop in plan.stops for a in stop['actions'] if a['kind'] == 'wait']
        self.assertEqual(observed, [1, 2, 4, 4, 6, 6, 7, 8, 9, 10, 12, 14, 15, 19, 20, 21, 22, 23, 24])
        self.assertTrue(all(not p.stop for p in self.original[:-1]))

    def test_two_views_keep_the_required_left_right_sequence(self):
        stop = next(s for s in self.plan.stops if s['point_ids'] == [6])
        base = math.radians(stop['arrival_yaw_deg'])
        angles = [round(math.degrees(core.wrap(math.radians(a['yaw_deg']) - base)))
                  for a in stop['actions'] if a['kind'] == 'turn']
        self.assertEqual(angles[:3], [90, 0, -90])
        self.assertLessEqual(abs(angles[-1]), 3)
        self.assertEqual([a['task'] for a in stop['actions'] if a['kind'] == 'wait'],
                         ['street_A_3', 'street_B_1'])

    def test_corner_before_car_one_and_turnaround_after_street_view(self):
        stop = next(s for s in self.plan.stops if s['point_ids'] == [18, 19])
        actions = stop['actions']
        self.assertEqual(actions[0]['purpose'], '路径转向')
        wait = next(i for i, a in enumerate(actions) if a['kind'] == 'wait')
        self.assertEqual(actions[wait]['task'], 'plate_1')
        yaw = math.radians(actions[wait - 1]['yaw_deg'])
        expected = math.atan2(self.original[20].y - self.original[18].y,
                              self.original[20].x - self.original[18].x) - math.pi / 2
        self.assertAlmostEqual(core.wrap(yaw - expected), 0)
        turnaround = next(s for s in self.plan.stops if s['point_ids'] == [15, 16])
        self.assertEqual(turnaround['actions'][0]['purpose'], 'street_B_3')
        self.assertEqual(turnaround['actions'][-1]['purpose'], '路径转向')
        end = self.plan.points[-1]
        street = self.original[25]
        self.assertAlmostEqual(end.yaw, math.atan2(street.y - end.y, street.x - end.x))

    def test_missing_or_invalid_metadata_rejected_before_motion(self):
        for field, bad in [('logical_id', None), ('task_views', 'not a list'),
                           ('task_views', [{'task': 'x', 'offset_deg': float('nan')}])]:
            points = copy.deepcopy(self.original)
            points[2].info[field] = bad
            with self.assertRaises(ValueError):
                tasks.build_plan(points)

    def test_failed_turn_never_waits_or_runs_later_tasks(self):
        class Failure(object):
            def pose(self):
                return (0, 0, 0)

            def turn_to(self, yaw, record, **options):
                return {'ok': False, 'reason': 'alignment failure'}

            def hold(self, seconds, record):
                raise AssertionError('wait started after failed turn')

        stop = next(s for s in self.plan.stops if s['point_ids'] == [6])
        record = []
        self.assertFalse(tasks.execute_stop(Failure(), stop, record))
        self.assertEqual(len(record), 1)
        self.assertFalse(record[0]['ok'])

    def test_both_routes_continue_after_small_a1_turn_residual(self):
        class Driver(object):
            def pose(self):
                return (0, 0, 0)

            def turn_to(self, yaw, record, turn_fallback_tolerance):
                if abs(math.degrees(turn_fallback_tolerance) - 10) > 1e-9:
                    raise AssertionError('unexpected observation limit')
                return {'ok': True, 'accepted_turn_error_deg': -3.7, 'turn_corrections': 2}

            def hold(self, seconds, record):
                return {'ok': True}

        for filename in (CURRENT_ROUTE_1, CURRENT_ROUTE_2):
            plan = tasks.build_plan(core.load_route(filename))
            stop = next(stop for stop in plan.stops if any(
                action.get('task') == 'street_A_1' for action in stop['actions']))
            records, messages = [], []
            self.assertTrue(tasks.execute_stop(Driver(), stop, records, announce=messages.append))
            self.assertEqual([entry['kind'] for entry in records], ['turn', 'wait', 'turn'])
            self.assertEqual(records[0]['accepted_turn_error_deg'], -3.7)
            self.assertEqual(records[2]['accepted_turn_error_deg'], -3.7)
            self.assertTrue(any('偏-3.700' in message for message in messages))
            self.assertFalse(any(action.get('allow_small_residual')
                                 for action in plan.stops[-2]['actions'] if action['kind'] == 'turn'))

    def test_both_routes_align_from_stopped_pose_before_each_light(self):
        class GateDriver(object):
            def __init__(self, point, turn_ok):
                self.stopped_pose = (point.x + 0.04, point.y - 0.03, math.radians(-15))
                self.params = core.DriveParams()
                self.turn_ok = turn_ok
                self.calls = []

            def pose(self):
                return self.stopped_pose

            def turn_to(self, yaw, record):
                self.calls.append(('turn', yaw))
                self.stopped_pose = self.stopped_pose[:2] + (yaw,)
                return {'ok': self.turn_ok}

        class GateRecognizer(object):
            def over_time(self):
                return True

            def act(self, driver, task, record):
                driver.calls.append(('wait', task))
                return {'ok': True, 'light_released': True}

        for filename in (CURRENT_ROUTE_1, CURRENT_ROUTE_2):
            plan = tasks.build_plan(core.load_route(filename))
            seen = []
            for index, stop in enumerate(plan.stops):
                if not stop['actions']:
                    continue
                light = stop['actions'][-1].get('task')
                if light not in tasks.TRAFFIC_LIGHT_TASKS:
                    continue
                seen.append(light)
                self.assertEqual([action['kind'] for action in stop['actions']], ['turn', 'wait'])
                next_leg = plan.legs[index + 1]
                driver = GateDriver(next_leg[0], turn_ok=True)
                records = []
                self.assertTrue(tasks.execute_stop(driver, stop, records, recognizer=GateRecognizer()))
                expected = math.atan2(next_leg[1].y - driver.pose()[1], next_leg[1].x - driver.pose()[0])
                self.assertEqual([call[0] for call in driver.calls], ['turn', 'wait'])
                self.assertAlmostEqual(driver.calls[0][1], expected)
                self.assertEqual(driver.calls[1][1], light)
                self.assertAlmostEqual(records[0]['actual_target_yaw_deg'], math.degrees(expected))
                tracker = core.RouteTracker(driver.pose()[:2], next_leg[1:], start_yaw=driver.pose()[2])
                self.assertGreater(tracker.step(driver.pose(), 0.05)[0], 0)

                failed_driver = GateDriver(next_leg[0], turn_ok=False)
                self.assertFalse(tasks.execute_stop(failed_driver, stop, [], recognizer=GateRecognizer()))
                self.assertEqual([call[0] for call in failed_driver.calls], ['turn'])

                within_tolerance = GateDriver(next_leg[0], turn_ok=False)
                within_tolerance.stopped_pose = within_tolerance.pose()[:2] + (expected + math.radians(5),)
                records = []
                self.assertTrue(tasks.execute_stop(within_tolerance, stop, records, recognizer=GateRecognizer()))
                self.assertEqual(within_tolerance.calls, [('wait', light)])
                self.assertTrue(records[0]['already_aligned'])
            self.assertEqual(seen, list(tasks.TRAFFIC_LIGHT_TASKS))

    def test_interrupt_keeps_incomplete_wait_in_log(self):
        class Interrupted(object):
            def pose(self):
                return (0, 0, 0)

            def turn_to(self, yaw, record, **options):
                return {'ok': True}

            def hold(self, seconds, record):
                record.append([0, 0, 0])
                raise KeyboardInterrupt()

        stop = next(s for s in self.plan.stops if s['point_ids'] == [1])
        record = []
        with self.assertRaises(KeyboardInterrupt):
            tasks.execute_stop(Interrupted(), stop, record)
        self.assertEqual([action['kind'] for action in record], ['turn', 'wait'])
        self.assertTrue(record[0]['ok'])
        self.assertFalse(record[1]['ok'])
        self.assertTrue(record[1]['placeholder'])

    def test_full_route_views_waits_and_parking_with_real_delay_model(self):
        polyline = [(p.x, p.y) for p in self.original]
        results = []
        for seed in (1, 2, 3, 4):
            driver = SimDriver(self.plan.points[0], polyline, seed)
            for leg, stop in zip(self.plan.legs, self.plan.stops):
                self.assertTrue(driver.drive(leg[1:], [])['ok'])
                self.assertTrue(tasks.execute_stop(driver, stop, [], announce=lambda text: None))
            self.assertEqual(len(driver.waits), 19)
            self.assertTrue(all(abs(t - 1) < 1e-7 for t in driver.waits))
            end = self.plan.points[-1]
            error = math.hypot(driver.robot.x - end.x, driver.robot.y - end.y)
            self.assertLess(error, 0.055)
            self.assertLess(driver.max_cross, 0.08)
            self.assertLess(abs(core.wrap(driver.robot.yaw - end.yaw)), math.radians(3))
            results.append((driver.elapsed, driver.max_cross * 100, error * 100))
        print('task route simulation: %r' % results)


class CurrentRouteOneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = core.load_route(CURRENT_ROUTE_1, force_last_stop=False)
        cls.plan = tasks.build_plan(cls.source)
        cls.actions = {stop['point_ids'][0]: stop['actions'] for stop in cls.plan.stops}

    def test_turnaround_and_first_plate_have_no_extra_turns(self):
        turnaround = self.actions[15]
        self.assertEqual([action['kind'] for action in turnaround], ['turn', 'wait', 'turn'])
        self.assertEqual(turnaround[1]['task'], 'street_B_3')
        after, following = self.source[16:18]
        departure = math.atan2(following.y - after.y, following.x - after.x)
        self.assertAlmostEqual(math.radians(turnaround[-1]['yaw_deg']), departure)

        first_plate = self.actions[18]
        self.assertEqual([action['kind'] for action in first_plate], ['wait', 'turn'])
        self.assertEqual(first_plate[0]['task'], 'plate_1')

    def test_opposite_views_share_a_stop_without_moving_traffic_light(self):
        for point_id, first, second in ((8, 'street_B_2', 'building_C'), (20, 'plate_2', 'trash')):
            actions = self.actions[point_id]
            turns = [action for action in actions[:-1] if action['kind'] == 'turn']
            self.assertEqual([action['task'] for action in actions if action['kind'] == 'wait'],
                             [first, second])
            self.assertEqual([action['point_id'] for action in actions], [point_id] * len(actions))
            if point_id == 8:
                self.assertEqual(len(turns), 2)
                self.assertEqual(turns[-1]['turn_direction'], 1)
                angle = abs(core.wrap(math.radians(turns[-1]['yaw_deg'] - turns[0]['yaw_deg'])))
                self.assertAlmostEqual(angle, math.pi)
            else:
                self.assertEqual(len(turns), 3)
                for start, end in zip(turns, turns[1:]):
                    angle = core.wrap(math.radians(end['yaw_deg'] - start['yaw_deg']))
                    self.assertAlmostEqual(angle, math.pi / 2)
        self.assertEqual([action['task'] for action in self.actions[9] if action['kind'] == 'wait'],
                         ['traffic_light_2'])
        self.assertIn([20, 21], [stop['point_ids'] for stop in self.plan.stops])
        self.assertNotIn(21, [point.info['logical_id'] for point in self.plan.points])
        self.assertEqual(self.plan.wait_count, 20)

    def test_last_segment_reverses_into_parking_without_turning_in_the_bay(self):
        approach_leg, parking_leg = self.plan.legs[-2:]
        self.assertEqual([point.info['logical_id'] for point in approach_leg], [25, 26])
        self.assertEqual([point.info['logical_id'] for point in parking_leg], [26, 27])
        self.assertEqual([point.info['logical_id'] for point in self.plan.points if point.reverse], [27])
        staging, parking = parking_leg
        self.assertTrue(staging.stop)
        street_heading = math.atan2(staging.y - parking.y, staging.x - parking.x)
        self.assertEqual([action['kind'] for action in self.actions[26]], ['turn'])
        self.assertAlmostEqual(math.radians(self.actions[26][0]['yaw_deg']), street_heading)
        self.assertIsNone(parking.yaw)
        self.assertEqual(self.actions[27], [])

        approach = copy.copy(approach_leg[0])
        approach.yaw = math.radians(approach.info['departure_yaw_deg'])
        driver = SimDriver(approach, [(point.x, point.y) for point in (approach, staging, parking)], seed=1)
        self.assertTrue(driver.drive(approach_leg[1:], [])['ok'])
        self.assertTrue(tasks.execute_stop(driver, self.plan.stops[-2], [], announce=lambda _: None))
        reverse_commands = []
        self.assertTrue(driver.drive(parking_leg[1:], reverse_commands)['ok'])
        self.assertTrue(any(speed < 0 for speed, _, _ in reverse_commands))
        self.assertTrue(all(speed <= 0 for speed, _, _ in reverse_commands))
        self.assertLess(math.hypot(driver.robot.x - parking.x, driver.robot.y - parking.y), 0.055)
        self.assertLess(abs(core.wrap(driver.robot.yaw - street_heading)), math.radians(3))


class DriverHoldTests(unittest.TestCase):
    def setUp(self):
        # 纯内存API桩；不创建ROS节点、master或socket。
        self.names = ['rospy', 'tf', 'geometry_msgs.msg', 'nav_msgs.msg', 'sensor_msgs.msg',
                      'std_msgs.msg', 'visualization_msgs.msg', 'omni_ros']
        self.saved = {name: sys.modules.get(name) for name in self.names}
        for name in self.names:
            sys.modules[name] = types.ModuleType(name)
        sys.modules['rospy'].is_shutdown = lambda: False
        for name, attrs in [('geometry_msgs.msg', ['PoseStamped', 'PoseWithCovarianceStamped', 'Twist']),
                            ('nav_msgs.msg', ['Odometry', 'Path']), ('sensor_msgs.msg', ['LaserScan']),
                            ('std_msgs.msg', ['String']), ('visualization_msgs.msg', ['Marker', 'MarkerArray'])]:
            for attr in attrs:
                setattr(sys.modules[name], attr, object)
        sys.modules['std_msgs.msg'].String = lambda value: value
        sys.modules.pop('omni_ros')
        import omni_ros
        self.module = omni_ros

    def tearDown(self):
        for name, value in self.saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value

    def test_hold_sends_only_zero_and_stops_on_health_failure_or_interrupt(self):
        class Clock(object):
            now = 0
            def time(self):
                return self.now
            def sleep(self, seconds):
                self.now += seconds

        clock = Clock()
        self.module.time = clock
        driver = self.module.OmniDriver.__new__(self.module.OmniDriver)
        driver.rate = 20
        driver.pose = lambda: (0, 0, 0)
        driver.health = lambda: None
        commands, stopped = [], []
        driver.publish = lambda *command: commands.append(command)
        driver.stop = lambda: stopped.append(True)
        result = driver.hold(1.0, record=[])
        self.assertTrue(result['ok'])
        self.assertGreaterEqual(clock.now, 1)
        self.assertGreaterEqual(len(commands), 20)
        self.assertEqual(set(commands), {(0, 0, 0)})
        self.assertEqual(len(stopped), 1)
        driver.health = lambda: 'scan stale'
        self.assertFalse(driver.hold(1.0)['ok'])
        self.assertEqual(len(stopped), 2)
        def interrupt():
            raise KeyboardInterrupt()
        driver.health = interrupt
        with self.assertRaises(KeyboardInterrupt):
            driver.hold(1.0)
        self.assertEqual(len(stopped), 3)

    def test_actual_driver_rotation_never_requests_translation(self):
        import threading
        robot = SimRobot(0, 0, 0, seed=1, noise=0)
        commands = []
        current = [0, 0, 0]

        class Clock(object):
            now = 0
            def time(self):
                return self.now
            def sleep(self, seconds):
                robot.step(tuple(current), seconds)
                self.now += seconds

        class Sink(object):
            def publish(self, message):
                pass

        clock = Clock()
        self.module.time = clock
        driver = self.module.OmniDriver.__new__(self.module.OmniDriver)
        driver.params, driver.rate = parameters(), 20
        driver.pose, driver.health = robot.pose, lambda: None
        driver.scan_points, driver.lock, driver.state_pub = [], threading.Lock(), Sink()
        def publish(*command):
            current[:] = command
            commands.append(command)
        driver.publish = publish
        result = driver.turn_to(math.pi / 2, record=[])
        self.assertTrue(result['ok'], result)
        self.assertLessEqual(abs(result['yaw_error_deg']), 3)
        self.assertTrue(any(c[2] for c in commands))
        self.assertTrue(all(c[0] == c[1] == 0 for c in commands))
        self.assertEqual(commands[-1], (0, 0, 0))

    def test_entrypoint_runs_requested_legs_and_saves_interrupted_task(self):
        import omni_run
        original = (sys.argv, omni_run.time, omni_run.LOG_DIR)
        directory = tempfile.mkdtemp(prefix='cruise_tasks_entry_')
        real_time = omni_run.time
        instances = []

        class Clock(object):
            now = 0
            def time(self):
                return self.now
            def sleep(self, seconds):
                self.now += seconds
            def strftime(self, pattern):
                return real_time.strftime(pattern)

        clock = Clock()
        class Motion(object):
            abort = False
            accept_departure = False
            def __init__(self, params):
                self.p = (-0.008, -0.071, 0)
                self.waits, self.stops = 0, 0
                instances.append(self)
            def pose(self):
                return self.p
            def wait_ready(self):
                pass
            def check_exclusive(self):
                pass
            def show_route(self, *args):
                pass
            def drive(self, points, record, departure_yaw_tolerance=None):
                last = points[-1]
                self.p = (last.x, last.y, self.p[2] if last.yaw is None else last.yaw)
                clock.sleep(0.2)
                return dict(ok=True, elapsed=0.2, xy_error_cm=0, yaw_error_deg=0, blocked_s=0)
            def turn_to(self, yaw, record, **options):
                self.p = (self.p[0], self.p[1], yaw)
                clock.sleep(0.2)
                if self.accept_departure and self.waits == 2 and options.get('turn_fallback_tolerance'):
                    self.p = self.p[:2] + (yaw - math.radians(9),)
                    return dict(ok=True, elapsed=0.2, accepted_turn_error_deg=9, turn_corrections=2)
                return dict(ok=True, elapsed=0.2)
            def hold(self, seconds, record):
                self.waits += 1
                if self.abort and self.waits == 2:
                    raise KeyboardInterrupt()
                clock.sleep(seconds)
                return dict(ok=True, elapsed=seconds)
            def stop(self):
                self.stops += 1

        self.module.OmniDriver = Motion
        sys.modules['rospy'].init_node = lambda *args, **kwargs: None
        try:
            omni_run.time, omni_run.LOG_DIR = clock, directory
            for abort, accept_departure in ((False, False), (True, False), (False, True)):
                Motion.abort = abort
                Motion.accept_departure = accept_departure
                sys.argv = ['omni_run', ROUTE, '--speed', '0.35', '--turn', '1.25',
                            '--task-stops', '--to-leg', '4' if accept_departure else '2', '--yes']
                if abort:
                    with self.assertRaises(KeyboardInterrupt):
                        omni_run.main()
                else:
                    omni_run.main()
                self.assertEqual(instances[-1].stops, 1)
            logs = []
            for filename in os.listdir(directory):
                with open(os.path.join(directory, filename)) as stream:
                    logs.append(json.load(stream))
            self.assertEqual(len(logs), 3)
            success = next(log for log in logs if log['ok'] and log['to_leg'] == 2)
            self.assertEqual(len(success['legs']), 2)
            self.assertEqual(sum(a['kind'] == 'wait' and a['ok'] for leg in success['legs']
                                 for a in leg['actions']), 2)
            interrupted = next(log for log in logs if not log['ok'])
            self.assertTrue(interrupted['interrupted'])
            self.assertFalse(interrupted['legs'][-1]['ok'])
            self.assertFalse(interrupted['legs'][-1]['actions'][-1]['ok'])
            continued = next(log for log in logs if log['to_leg'] == 4)
            self.assertTrue(continued['ok'])
            self.assertEqual(continued['legs'][1]['actions'][-1]['accepted_turn_error_deg'], 9)
            self.assertAlmostEqual(continued['legs'][2]['departure_yaw_tolerance_deg'], 10)
            self.assertNotIn('departure_yaw_tolerance_deg', continued['legs'][3])
        finally:
            sys.argv, omni_run.time, omni_run.LOG_DIR = original
            shutil.rmtree(directory)


if __name__ == '__main__':
    unittest.main()

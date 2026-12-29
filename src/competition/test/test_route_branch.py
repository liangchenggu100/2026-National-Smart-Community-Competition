# -*- coding: utf-8 -*-
"""路线1/2在禁行牌处分岔：真实路线文件可合并；分两次执行停点 = 所选路线完整停点动作；路线2坐标来源。"""
from __future__ import division, print_function
import math
import os
import sys
import unittest
import yaml
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
import cruise_tasks
import omni_core as core

R1 = os.path.join(HERE, '..', 'routes', 'route_1_reteach_20261120_tasks.yaml')
R2 = os.path.join(HERE, '..', 'routes', 'route_2_fused_20261123_tasks.yaml')


class Driver(object):
    def __init__(self):
        self.calls = []

    def pose(self):
        return (3.36, 0.51, math.radians(88))

    def turn_to(self, yaw, record=None, **options):
        self.calls.append(('turn', round(math.degrees(yaw), 1)))
        return {'ok': True}

    def hold(self, seconds, record=None):
        self.calls.append(('wait',))
        return {'ok': True}


class BranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p1 = cruise_tasks.build_plan(core.load_route(R1, force_last_stop=False))
        cls.p2 = cruise_tasks.build_plan(core.load_route(R2, force_last_stop=False))

    def test_real_routes_branch_at_sign(self):
        leg, action = cruise_tasks.sign_branch(self.p1, self.p2)
        self.assertEqual(leg, 2)
        self.assertEqual(self.p1.stops[leg]['actions'][action]['task'], 'sign')
        self.assertNotEqual(self.p1.stops[leg]['actions'][-1], self.p2.stops[leg]['actions'][-1])

    def test_split_execution_equals_chosen_route(self):
        leg, action = cruise_tasks.sign_branch(self.p1, self.p2)
        for chosen in (self.p1, self.p2):
            full, split = Driver(), Driver()
            quiet = lambda *a: None
            cruise_tasks.execute_stop(full, chosen.stops[leg], [], announce=quiet)
            yaw = split.pose()[2]
            cruise_tasks.execute_stop(split, self.p1.stops[leg], [], announce=quiet, last=action + 1, arrived_yaw=yaw)
            cruise_tasks.execute_stop(split, chosen.stops[leg], [], announce=quiet, first=action + 1, arrived_yaw=yaw)
            self.assertEqual(full.calls, split.calls)

    def test_route2_tail_uses_route1_coordinates(self):
        r1 = {p['logical_id']: p for p in yaml.safe_load(open(R1))['points']}
        r2 = {p['logical_id']: p for p in yaml.safe_load(open(R2))['points']}
        for a, b in ((28, 27), (27, 26), (26, 25), (25, 24),
                     (22, 21), (21, 20), (20, 19), (11, 8), (12, 8), (8, 12)):
            self.assertEqual((r2[a]['x'], r2[a]['y']), (r1[b]['x'], r1[b]['y']))
        for lid in range(5):
            self.assertEqual(r2[lid], r1[lid])

    def test_route2_adds_side_sign_check_at_route1_point5(self):
        # 11-28：4号点无牌走路线2时，到路线1逻辑点5左转90°再识别一次禁行牌，再右转回正直行
        s1 = core.load_route(R1, force_last_stop=False)
        raw2 = core.load_route(R2, force_last_stop=False)
        s2 = cruise_tasks.add_side_sign_check(s1, raw2)
        self.assertEqual(len(s2), len(raw2) + 1)
        self.assertEqual([p.info['logical_id'] for p in s2], list(range(len(s2))))
        side = s2[5]
        corner = [p for p in s1 if p.info.get('point_name') == 'a3_corner'][0]
        self.assertEqual((side.info['point_name'], side.x, side.y), ('sign_side', corner.x, corner.y))
        self.assertEqual(s2[4].info['point_name'], 'sign')
        self.assertEqual(s2[6].info['point_name'], raw2[5].info['point_name'])
        p1, p2 = cruise_tasks.build_plan(s1), cruise_tasks.build_plan(s2)
        leg, action = cruise_tasks.sign_branch(p1, p2)
        stop = p2.stops[leg + 1]
        self.assertEqual(stop['point_ids'], [5])
        kinds = [(a['kind'], a.get('task') or a.get('purpose')) for a in stop['actions']]
        self.assertEqual(kinds, [('turn', 'sign'), ('wait', 'sign'), ('turn', '复位到行驶方向')])
        left = math.radians(stop['actions'][0]['yaw_deg'] - stop['arrival_yaw_deg'])
        back = math.radians(stop['actions'][2]['yaw_deg'] - stop['actions'][0]['yaw_deg'])
        self.assertAlmostEqual(math.degrees(core.wrap(left)), 90.0, delta=0.1)
        self.assertAlmostEqual(math.degrees(core.wrap(back)), -90.0, delta=5.0)
        # 已插入过不重复插；路线1不受影响
        self.assertEqual(len(cruise_tasks.add_side_sign_check(s1, s2)), len(s2))
        self.assertNotIn('sign_side', [p.info.get('point_name') for p in p1.points])

    def test_mismatched_common_part_rejected(self):
        moved = core.load_route(R2, force_last_stop=False)
        moved[1].x += 0.2
        with self.assertRaises(ValueError):
            cruise_tasks.sign_branch(self.p1, cruise_tasks.build_plan(moved))

    def test_route_two_mirrors_tasks_and_keeps_its_own_turnaround_location(self):
        actions = {stop['point_ids'][0]: stop['actions'] for stop in self.p2.stops}
        for point_id, expected in ((11, ['street_B_2', 'building_C']), (14, ['street_A_3', 'street_B_3']),
                                   (17, ['traffic_light_2']), (19, ['plate_1']), (21, ['plate_2', 'trash'])):
            self.assertEqual([action['task'] for action in actions[point_id] if action['kind'] == 'wait'],
                             expected)
        self.assertEqual([action['kind'] for action in actions[19]], ['wait', 'turn'])
        self.assertEqual([action['turn_direction'] for action in actions[11] if 'turn_direction' in action], [-1])
        self.assertEqual(len(actions[15]), 1)
        self.assertEqual(actions[15][0]['turn_direction'], 1)
        self.assertEqual([p.info['logical_id'] for p in self.p2.legs[-1]], [27, 28])
        self.assertTrue(self.p2.legs[-1][-1].reverse)
        self.assertIsNone(self.p2.legs[-1][-1].yaw)

    def test_both_active_routes_have_two_distinct_parking_observations(self):
        r1 = {p['logical_id']: p for p in yaml.safe_load(open(R1))['points']}
        r2 = {p['logical_id']: p for p in yaml.safe_load(open(R2))['points']}
        for route, first, second in ((r1, 24, 25), (r2, 25, 26)):
            self.assertEqual(route[first]['tag'], 'bike_area_1')
            self.assertEqual(route[second]['tag'], 'bike_area_2')
            self.assertEqual(route[first]['point_name'], 'bike')
            self.assertEqual(route[second]['point_name'], 'bike_2')
            self.assertEqual(route[first]['task_views'][0]['task'], 'bike_area_1')
            self.assertEqual(route[second]['task_views'][0]['task'], 'bike_area_2')
            self.assertGreater(math.hypot(route[first]['x'] - route[second]['x'],
                                          route[first]['y'] - route[second]['y']), 0.4)
        self.assertEqual((r2[25]['x'], r2[25]['y']), (r1[24]['x'], r1[24]['y']))
        self.assertEqual((r2[26]['x'], r2[26]['y']), (r1[25]['x'], r1[25]['y']))


if __name__ == '__main__':
    unittest.main()

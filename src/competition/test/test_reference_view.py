# -*- coding: utf-8 -*-
"""观察方向按参考路段取地图绝对朝向（11-26 停车区 bike/bike_2）：到达偏差不影响最终朝向。"""
from __future__ import division, print_function
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
import omni_core as core
import cruise_tasks as tasks


def route(reference):
    view = {'task': 'bike_area_1', 'offset_deg': -90}
    if reference:
        view['reference_points'] = ['bike', 'bike_2']
    info = [dict(logical_id=0, point_name='start'), dict(logical_id=1, point_name='b'),
            dict(logical_id=2, point_name='bike', task_views=[view]), dict(logical_id=3, point_name='bike_2'),
            dict(logical_id=4, point_name='park')]
    xy = [(0, 0), (0, -1), (0.1, -1.2), (0.1, -2.0), (0.1, -3.0)]
    return [core.Waypoint(x, y, None, False, '', i) for (x, y), i in zip(xy, info)]


class ReferenceViewTests(unittest.TestCase):
    def target(self, reference):
        plan = tasks.build_plan(route(reference))
        for stop in plan.stops:
            for action in stop['actions']:
                if action.get('purpose') == 'bike_area_1':
                    return action
        raise AssertionError('no view turn')

    def test_reference_view_is_absolute_and_square_to_row(self):
        action = self.target(True)
        self.assertFalse(action['arrival_relative'])
        self.assertAlmostEqual(abs(action['yaw_deg']), 180.0, places=3)   # 排方向 -90° 再右转 90°（±180 同向）

    def test_default_view_still_follows_arrival(self):
        action = self.target(False)
        self.assertTrue(action['arrival_relative'])
        arrival = math.degrees(math.atan2(-0.2, 0.1))
        self.assertAlmostEqual(action['yaw_deg'], core.wrap(math.radians(arrival - 90)) * 180 / math.pi, places=3)


if __name__ == '__main__':
    unittest.main()

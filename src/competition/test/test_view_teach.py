# -*- coding: utf-8 -*-
"""观察方向重教：偏角 = 当前朝向 - 到达方向；与 cruise_tasks 的到达方向一致；真实路线做核对。"""
from __future__ import division, print_function
import copy
import math
import os
import sys
import unittest
import yaml
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
import view_teach as V
import cruise_tasks
import omni_core as core

ROUTE = os.path.join(HERE, '..', 'routes', 'route_1_reteach_20261120_tasks.yaml')


class ViewTeachTests(unittest.TestCase):
    def test_headings_match_plan(self):
        data = yaml.safe_load(open(ROUTE))
        plan = cruise_tasks.build_plan(core.load_route(ROUTE, force_last_stop=False))
        heads = V.arrival_headings(data['points'])
        for stop in plan.stops:
            lid = stop['point_ids'][0]
            self.assertAlmostEqual(math.degrees(heads[lid][0]), stop['arrival_yaw_deg'], places=3)

    def test_offset_recorded_relative_to_arrival(self):
        data = yaml.safe_load(open(ROUTE))
        points = copy.deepcopy(data['points'])
        point, view = V.find_task(points, 'building_C')
        heading = V.arrival_headings(points)[point['logical_id']][0]
        old, new, _ = V.apply_offset(points, 'building_C', heading + math.radians(75))
        self.assertAlmostEqual(new, 75.0, places=1)
        self.assertEqual(V.find_task(points, 'building_C')[1]['offset_deg'], 75.0)
        self.assertIsNone(V.apply_offset(points, 'nope', 0))


if __name__ == '__main__':
    unittest.main()

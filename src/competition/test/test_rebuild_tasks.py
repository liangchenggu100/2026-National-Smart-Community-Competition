# -*- coding: utf-8 -*-
"""重教后生成任务路线：坐标替换、同位置点、点数不符拒绝；用真实旧任务路线做模板。"""
from __future__ import print_function

import os
import sys
import unittest

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
import rebuild_tasks  # noqa: E402

TEMPLATE = os.path.join(HERE, '..', 'routes', 'route_1_reteach_full_20261115_tasks.yaml')
RAW = os.path.join(HERE, '..', 'routes', 'route_1_reteach_full_20261115.yaml')


class RebuildTests(unittest.TestCase):
    def setUp(self):
        with open(TEMPLATE) as stream:
            self.template = yaml.safe_load(stream)
        with open(RAW) as stream:
            self.raw = yaml.safe_load(stream)['points']

    def test_original_raw_reproduces_template_coordinates(self):
        out, _ = rebuild_tasks.rebuild(self.raw, self.template)
        for new, old in zip(out['points'], self.template['points']):
            self.assertAlmostEqual(new['x'], old['x'], places=4)
            self.assertAlmostEqual(new['y'], old['y'], places=4)
            self.assertEqual(new.get('task_views'), old.get('task_views'))

    def test_shifted_points_and_same_position_anchor(self):
        raw = [dict(p, x=p['x'] + 0.05) for p in self.raw]
        raw[16] = dict(raw[16], x=raw[15]['x'] + 0.1)
        out, notes = rebuild_tasks.rebuild(raw, self.template)
        by_id = {p['logical_id']: p for p in out['points']}
        self.assertAlmostEqual(by_id[0]['x'], self.raw[0]['x'] + 0.05, places=4)
        self.assertEqual((by_id[16]['x'], by_id[16]['y']), (by_id[15]['x'], by_id[15]['y']))
        self.assertTrue(any('点16 与点15' in n for n in notes))

    def test_wrong_count_rejected(self):
        with self.assertRaises(ValueError):
            rebuild_tasks.rebuild(self.raw[:-1], self.template)


if __name__ == '__main__':
    unittest.main()

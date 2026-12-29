# -*- coding: utf-8 -*-
"""只重教个别点：只改指定点；两条路线同一位置一起改；改完两条路线仍能在禁行牌处合并。"""
from __future__ import division, print_function
import copy
import os
import shutil
import sys
import tempfile
import unittest
import yaml
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
import fix_point as F
import cruise_tasks
import omni_core as core


class FixPointTests(unittest.TestCase):
    def setUp(self):
        self.routes = [F.load(F.ROUTE_1), F.load(F.ROUTE_2)]

    def plans(self, routes):
        out = []
        for route in routes:
            path = tempfile.mktemp(suffix='.yaml')
            with open(path, 'w') as stream:
                yaml.safe_dump(route, stream, allow_unicode=True)
            out.append(cruise_tasks.build_plan(core.load_route(path, force_last_stop=False)))
            os.remove(path)
        return out

    def test_route1_only_point_changes_alone(self):
        routes = copy.deepcopy(self.routes)
        before = copy.deepcopy(routes)
        changed = F.apply_fix(routes, 0, 22, 0.66, 2.20)      # 3号车位，路线2里也是同一位置
        moved = [(c[0], c[1]) for c in changed]
        self.assertIn((0, 22), moved)
        for index, route in enumerate(routes):
            for a, b in zip(route['points'], before[index]['points']):
                if (index, a['logical_id']) not in moved:
                    self.assertEqual((a['x'], a['y']), (b['x'], b['y']))

    def test_common_point_changes_both_and_branch_still_valid(self):
        routes = copy.deepcopy(self.routes)
        changed = F.apply_fix(routes, 0, 2, 2.72, -0.04)
        self.assertEqual(sorted((c[0], c[1]) for c in changed), [(0, 2), (1, 2)])
        plan1, plan2 = self.plans(routes)
        cruise_tasks.sign_branch(plan1, plan2)

    def test_route2_only_point(self):
        routes = copy.deepcopy(self.routes)
        changed = F.apply_fix(routes, 1, 15, 2.52, 1.21)       # 路线2掉头点，路线1没有
        self.assertEqual([(c[0], c[1]) for c in changed], [(1, 15)])
        with self.assertRaises(ValueError):
            F.apply_fix(routes, 0, 99, 0, 0)

    def test_all_logical_points_have_one_name_per_physical_position(self):
        names = F.named_points(self.routes)
        self.assertEqual(len(names), 27)
        self.assertEqual(sum(len(members) for members in names.values()), 57)
        for members in names.values():
            self.assertEqual(len({(point['x'], point['y']) for _, point in members}), 1)
        self.assertEqual(F.resolve_point(self.routes, ' LIGHT1 '), (0, 1))
        self.assertEqual(F.resolve_point(self.routes, 'bike'), (0, 24))
        self.assertEqual(F.resolve_point(self.routes, 'bike_2'), (0, 25))
        self.assertEqual(F.resolve_point(self.routes, 'u_turn'), (1, 15))
        self.assertEqual(F.resolve_point(self.routes, 'r2 15'), (1, 15))
        with self.assertRaises(ValueError):
            F.resolve_point(self.routes, 'missing_point')

    def test_parking_point_names_update_both_routes(self):
        routes = copy.deepcopy(self.routes)
        first = F.apply_fix(routes, 0, 24, 0.61, 1.05)
        self.assertEqual(sorted((index, point_id) for index, point_id, _ in first), [(0, 24), (1, 25)])
        changed = F.apply_fix(routes, 0, 25, 0.58, 0.56)
        self.assertEqual(sorted((index, point_id) for index, point_id, _ in changed), [(0, 25), (1, 26)])
        for route_index, point_id in ((0, 25), (1, 26)):
            point = routes[route_index]['points'][point_id]
            self.assertEqual(point['point_name'], 'bike_2')
            self.assertEqual((point['x'], point['y']), (0.58, 0.56))
            self.assertEqual(point['tag'], 'bike_area_2')

    def test_declining_preview_does_not_change_routes(self):
        before = copy.deepcopy(self.routes)
        route_index, logical_id = F.resolve_point(self.routes, 'plate2')
        self.assertEqual(F.confirm_fix(self.routes, route_index, logical_id, 0.61, 2.80, lambda _: ''), [])
        self.assertEqual(self.routes, before)

    def test_accepted_short_name_updates_only_its_members_and_backs_up(self):
        before = copy.deepcopy(self.routes)
        route_index, logical_id = F.resolve_point(self.routes, 'plate2')
        changed = F.confirm_fix(self.routes, route_index, logical_id, 0.61, 2.80, lambda _: 'y')
        expected = {(0, 20), (0, 21), (1, 21), (1, 22)}
        self.assertEqual({(index, point_id) for index, point_id, _ in changed}, expected)
        for index, route in enumerate(before):
            for point in route['points']:
                if (index, point['logical_id']) in expected:
                    point.update(x=0.61, y=2.80)
        self.assertEqual(self.routes, before)
        cruise_tasks.sign_branch(*self.plans(self.routes))
        directory = tempfile.mkdtemp(prefix='fix_point_test_')
        original_routes_dir = F.ROUTES
        try:
            F.ROUTES = directory
            os.mkdir(os.path.join(directory, 'backup'))
            route_path = os.path.join(directory, 'route1.yaml')
            original = F.load(F.ROUTE_1)
            with open(route_path, 'w') as stream:
                yaml.safe_dump(original, stream, allow_unicode=True)
            backed_up = {}
            F.save(route_path, self.routes[0], backed_up)
            self.assertEqual(F.load(backed_up[route_path]), original)
            self.assertEqual(F.load(route_path), self.routes[0])
        finally:
            F.ROUTES = original_routes_dir
            shutil.rmtree(directory)

    def test_same_name_cannot_join_distinct_positions(self):
        self.routes[0]['points'][1]['point_name'] = 'a1'
        with self.assertRaises(ValueError):
            F.resolve_point(self.routes, 'a1')

    def test_named_selection_does_not_move_a_different_name_nearby(self):
        start = self.routes[0]['points'][0]
        park = self.routes[0]['points'][-1]
        for _, point in F.named_points(self.routes)['park']:
            point.update(x=start['x'] + 0.002, y=start['y'])
        original_park = copy.deepcopy(park)
        changed = F.apply_fix(self.routes, 0, 0, 0.02, 0.04)
        self.assertEqual({(index, point_id) for index, point_id, _ in changed}, {(0, 0), (1, 0)})
        self.assertEqual(park, original_park)

    def test_unnamed_routes_still_support_old_numbers(self):
        for route in self.routes:
            for point in route['points']:
                point.pop('point_name', None)
        route_index, logical_id = F.resolve_point(self.routes, '2')
        changed = F.apply_fix(self.routes, route_index, logical_id, 2.72, -0.04)
        self.assertEqual({(index, point_id) for index, point_id, _ in changed}, {(0, 2), (1, 2)})


if __name__ == '__main__':
    unittest.main()

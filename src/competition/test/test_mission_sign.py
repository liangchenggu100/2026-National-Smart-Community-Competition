# -*- coding: utf-8 -*-
"""视觉选路回归：共同段只走一次，失败停在分岔前；Python2/3。"""
from __future__ import division, print_function, unicode_literals

import copy
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

SCRIPTS = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'scripts'))
sys.path.insert(0, SCRIPTS)
import omni_core as core
from mission import Mission
from mission_io import RunStore, read_json
from mission_sign import SignSelector, common_sign_index, decision_from_frames, load_sign_config
from test_mission import FakeCamera, FakeDriver, FakeSpeech


def routes():
    W = core.Waypoint
    prefix = [W(0, 0, 0.0, stop=True, tag='start'), W(1, 0),
              W(2, 0, .7, stop=True, tag='sign')]
    first = prefix + [W(2, 1), W(3, 1, 0.0, stop=True, tag='park', reverse=True)]
    second = copy.deepcopy(prefix) + [W(2, -1), W(3, -1),
                                     W(3, -2, 0.0, stop=True, tag='park', reverse=True)]
    return {1: first, 2: second}


def decisions(*states):
    return [{'state': state} for state in states]


class BranchTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='sign_mission_test_')
        self.addCleanup(shutil.rmtree, self.root)
        self.store = RunStore.create(self.root, 'offline.yaml')
        self.branches = routes()

    def test_present_uses_route_one_and_drives_common_prefix_once(self):
        self.run_branch(True, 1)

    def test_absent_uses_route_two_and_drives_common_prefix_once(self):
        self.run_branch(False, 2)

    def run_branch(self, present, selected):
        driver = FakeDriver()
        calls = []
        def selector(camera, store, stopped_at, check):
            self.assertGreater(driver.stops, 0)
            self.assertEqual(len(driver.calls), 1)
            self.assertEqual(driver.calls[-1][-1].tag, 'sign')
            check()
            calls.append(stopped_at)
            return present
        mission = Mission(self.branches[1], driver, FakeCamera(), self.store, FakeSpeech(),
                          branches=self.branches, sign_selector=selector)
        self.assertTrue(mission.run())
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(driver.calls), 2)
        visited = [(p.x, p.y, p.tag) for leg in driver.calls for p in leg]
        expected = [(p.x, p.y, p.tag) for p in self.branches[selected][1:]]
        self.assertEqual(visited, expected)
        state = read_json(self.store.results_path)
        self.assertEqual(state['selected_route'], selected)
        self.assertIs(state['sign_present'], present)
        self.assertEqual(read_json(self.store.path('route.json')),
                         [p.to_dict() for p in self.branches[selected]])
        self.assertEqual(set(read_json(self.store.path('route_choices.json'))), set(('1', '2')))

    def test_sign_is_required_even_after_photo_deadline(self):
        driver = FakeDriver()
        seen = []
        def selector(*_):
            seen.append(True)
            return False
        self.assertTrue(Mission(self.branches[1], driver, FakeCamera(), self.store, FakeSpeech(),
                                branches=self.branches, sign_selector=selector, photo_deadline=0).run())
        self.assertEqual(seen, [True])
        self.assertEqual(driver.calls[0][-1].tag, 'sign')

    def test_selector_failure_or_invalid_result_stops_before_branch(self):
        def broken(*_):
            raise RuntimeError('相机没有新帧')
        for selector in (broken, lambda *_: None, lambda *_: 'absent', lambda *_: 0):
            store = RunStore.create(self.root, 'offline.yaml')
            driver = FakeDriver()
            self.assertFalse(Mission(self.branches[1], driver, FakeCamera(), store, FakeSpeech(),
                                     branches=self.branches, sign_selector=selector).run())
            self.assertEqual(len(driver.calls), 1)
            self.assertGreater(driver.stops, 0)
            state = read_json(store.results_path)
            self.assertEqual(state['status'], 'failed')
            self.assertNotIn('selected_route', state)

    def test_mismatched_prefix_coordinate_heading_action_direction_or_tag_is_rejected(self):
        self.assertEqual(common_sign_index(self.branches[1], self.branches[2]), 2)
        for index, field, value in ((1, 'x', 1.01), (2, 'yaw', .8), (1, 'stop', True),
                                     (1, 'reverse', True), (1, 'tag', 'other')):
            second = copy.deepcopy(self.branches[2])
            setattr(second[index], field, value)
            with self.assertRaises(ValueError):
                common_sign_index(self.branches[1], second)

    def test_missing_duplicate_unstopped_unoriented_or_endpoint_sign_is_rejected(self):
        variants = []
        for field, value in (('tag', ''), ('stop', False), ('yaw', None)):
            route = copy.deepcopy(self.branches[2])
            setattr(route[2], field, value)
            variants.append(route)
        route = copy.deepcopy(self.branches[2])
        route.insert(3, copy.deepcopy(route[2]))
        variants.append(route)
        variants.extend([[self.branches[2][2]] + self.branches[2][3:], self.branches[2][:3],
                         self.branches[2][:1] + self.branches[2][2:]])
        for second in variants:
            with self.assertRaises(ValueError):
                common_sign_index(self.branches[1], second)

    def test_missing_branch_selector_or_wrong_primary_prefix_is_rejected(self):
        for branches, selector in (({1: self.branches[1]}, lambda *_: True),
                                   ({}, lambda *_: True), (self.branches, None)):
            with self.assertRaises(ValueError):
                Mission(self.branches[1], FakeDriver(), FakeCamera(), self.store, FakeSpeech(),
                        branches=branches, sign_selector=selector)
        primary = copy.deepcopy(self.branches[1])
        primary[0].x += .1
        with self.assertRaises(ValueError):
            Mission(primary, FakeDriver(), FakeCamera(), self.store, FakeSpeech(),
                    branches=self.branches, sign_selector=lambda *_: True)

    def test_paired_dry_run_checks_routes_without_ros_or_camera(self):
        import mission
        previous = sys.argv
        first, second = os.path.join(self.root, 'one.yaml'), os.path.join(self.root, 'two.yaml')
        core.save_route(first, self.branches[1])
        core.save_route(second, self.branches[2])
        try:
            sys.argv = ['mission.py', first, '--route-2', second, '--dry-run']
            self.assertEqual(mission.main(), 0)
        finally:
            sys.argv = previous


class DecisionTests(unittest.TestCase):
    def test_three_present_or_five_absent_frames_are_required(self):
        self.assertIs(decision_from_frames(decisions(*(['present'] * 3))), True)
        self.assertIs(decision_from_frames(decisions(*(['absent'] * 5))), False)
        for states in (['present'] * 2, ['absent'] * 4, ['unknown'] * 5,
                       ['present', 'present', 'unknown', 'present', 'present'],
                       ['absent', 'absent', 'present', 'absent', 'absent'], []):
            with self.assertRaises(RuntimeError):
                decision_from_frames(decisions(*states))

    def test_unknown_resets_counts_and_a_later_stable_result_is_accepted(self):
        self.assertIs(decision_from_frames(decisions('present', 'present', 'unknown',
                                                     'present', 'present', 'present')), True)
        self.assertIs(decision_from_frames(decisions('absent', 'unknown',
                                                     *(['absent'] * 5))), False)

    def test_disabled_production_configuration_cannot_drive(self):
        path = os.path.join(SCRIPTS, '..', 'config', 'sign.yaml')
        # 离线读取模板可用；本测试复制配置后关闭，避免限制将来的现场启用。
        config = load_sign_config(path, require_enabled=False)
        root = tempfile.mkdtemp(prefix='sign_disabled_')
        self.addCleanup(shutil.rmtree, root)
        config['enabled'] = False
        filename = os.path.join(root, 'disabled.yaml')
        with open(filename, 'w') as stream:
            json.dump(config, stream)
        with self.assertRaises(ValueError):
            SignSelector(filename)

    def test_duplicate_or_pre_stop_frames_are_rejected_before_visual_worker(self):
        selector = object.__new__(SignSelector)
        for invalid in ('duplicate', 'stale'):
            root = tempfile.mkdtemp(prefix='sign_frames_')
            self.addCleanup(shutil.rmtree, root)
            store = RunStore.create(root, 'offline.yaml')
            class Camera(FakeCamera):
                def after(self, stopped_at, **kw):
                    frame, meta = FakeCamera.after(self, stopped_at, **kw)
                    if invalid == 'duplicate':
                        meta['sequence'] = 1
                    else:
                        meta['read_started'] = stopped_at
                    return frame, meta
            with self.assertRaises(RuntimeError):
                selector(Camera(), store, time.time(), lambda: None)
            self.assertFalse(os.path.exists(store.path('sign_result.json')))


if __name__ == '__main__':
    unittest.main()

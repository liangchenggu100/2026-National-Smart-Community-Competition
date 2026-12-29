# -*- coding: utf-8 -*-
"""地图保存成功/失败时的版本、回退和路线保留检查；不启动ROS。"""
from __future__ import print_function

import json
import os
import shutil
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
import save_cruise_map as maps


class MapSavingTests(unittest.TestCase):
    def setUp(self):
        self.ws = tempfile.mkdtemp(prefix='cruise_map_test_')
        self.root = os.path.join(self.ws, 'other', 'maps')
        old = os.path.join(self.root, 'old')
        os.makedirs(old)
        self.image = os.path.join(old, 'map.pgm')
        self.yaml = os.path.join(old, 'map.yaml')
        self.latest = os.path.join(self.root, 'latest.json')
        self.route = os.path.join(self.ws, 'src', 'competition', 'routes', 'route_1.yaml')
        os.makedirs(os.path.dirname(self.route))
        for path, data in ((self.image, b'old image'), (self.yaml, b'old yaml'),
                           (self.route, b'name: route_1\npoints: []\n')):
            with open(path, 'wb') as stream:
                stream.write(data)
        self.index = json.dumps(dict(map_yaml=self.yaml, map_image=self.image,
                                    start_pose_yaml=None)).encode('ascii')
        with open(self.latest, 'wb') as stream:
            stream.write(self.index)

    def tearDown(self):
        shutil.rmtree(self.ws)

    def fake_saver(self, prefix, image='map.pgm', resolution='0.02'):
        with open(prefix + '.pgm', 'wb') as stream:
            stream.write(b'P5\n1 1\n255\n\xff')
        with open(prefix + '.yaml', 'w') as stream:
            stream.write('image: %s\nresolution: %s\n' % (image, resolution))
        return 0

    def assert_old_preserved(self):
        for path, expected in ((self.latest, self.index), (self.image, b'old image'),
                               (self.yaml, b'old yaml'), (self.route, b'name: route_1\npoints: []\n')):
            with open(path, 'rb') as stream:
                self.assertEqual(stream.read(), expected)

    def test_success_versions_map_and_backs_up_old_coordinates(self):
        record = maps.save_map(self.ws, self.fake_saver)
        with open(self.latest) as stream:
            self.assertEqual(json.load(stream), record)
        self.assertNotEqual(record['map_yaml'], self.yaml)
        self.assertIsNone(record['start_pose_yaml'])
        self.assertTrue(record['routes_need_revalidation'])
        with tarfile.open(record['previous_map_backup']) as archive:
            old_index = archive.extractfile('other/maps/latest.json').read()
            old_route = archive.extractfile('src/competition/routes/route_1.yaml').read()
        self.assertEqual(old_index, self.index)
        with open(self.route, 'rb') as stream:
            self.assertEqual(stream.read(), old_route)
        with open(self.image, 'rb') as stream:
            self.assertEqual(stream.read(), b'old image')

    def test_saver_failure_keeps_current_map(self):
        with self.assertRaises(ValueError):
            maps.save_map(self.ws, lambda _prefix: 124)
        self.assert_old_preserved()

    def test_partial_files_do_not_replace_current_map(self):
        with self.assertRaises(ValueError):
            maps.save_map(self.ws, lambda _prefix: 0)
        self.assert_old_preserved()

    def test_bad_image_or_resolution_does_not_replace_current_map(self):
        for image, resolution in (('wrong.pgm', '0.02'), ('map.pgm', '-1'), ('map.pgm', '.nan')):
            with self.assertRaises(ValueError):
                maps.save_map(self.ws, lambda prefix: self.fake_saver(prefix, image, resolution))
            self.assert_old_preserved()

    def test_only_live_gmapping_is_accepted(self):
        maps.check_map_source([('/map', ['/slam_gmapping'])])
        for publishers in ([], [('/map', ['/map_server'])],
                           [('/map', ['/slam_gmapping', '/map_server'])]):
            with self.assertRaises(ValueError):
                maps.check_map_source(publishers)


if __name__ == '__main__':
    unittest.main()

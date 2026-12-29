# -*- coding: utf-8 -*-
"""无ROS：验证重教/续记/撤销/写盘失败时旧路线与备份的保留。"""
from __future__ import print_function

import os
import shutil
import sys
import tempfile
import unittest

SCRIPTS = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'scripts'))
sys.path.insert(0, SCRIPTS)
import omni_core as core
from omni_teach import RouteRecording


class TeachStorageTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp(prefix='navigation_teach_test_')
        self.route = os.path.join(self.directory, 'route_1.yaml')
        self.original = (b'# previous field route\nname: route_1\npoints:\n'
                         b'  - {x: 0, y: 0, action: stop, tag: start, yaw_deg: 0}\n'
                         b'  - {x: 1, y: 0, action: pass}\n')
        with open(self.route, 'wb') as stream:
            stream.write(self.original)

    def tearDown(self):
        shutil.rmtree(self.directory)

    def contents(self, path=None):
        with open(path or self.route, 'rb') as stream:
            return stream.read()

    def test_cancel_empty_new_session_preserves_previous_field_route(self):
        session = RouteRecording(self.route, new=True)
        self.assertEqual(session.points, [])
        self.assertFalse(session.save())
        self.assertEqual(self.contents(), self.original)
        self.assertFalse(os.path.exists(os.path.join(self.directory, 'backup')))

    def test_new_session_backs_up_before_first_point_and_preserves_task_tags(self):
        session = RouteRecording(self.route, new=True)
        session.append(core.Waypoint(2, 3, 0.2, True, 'start'))
        session.save()
        backup = session.backup_path
        self.assertEqual(self.contents(backup), self.original)
        session.append(core.Waypoint(2, 4, None, True, 'sign'))
        session.save()
        session.append(core.Waypoint(2, 3, 0.2, True, 'park', reverse=True))
        session.save()
        loaded = core.load_route(self.route, force_last_stop=False)
        self.assertEqual([p.tag for p in loaded], ['start', 'sign', 'park'])
        self.assertTrue(loaded[-1].reverse)
        self.assertAlmostEqual(loaded[0].yaw, 0.2, places=3)
        self.assertEqual(session.backup_path, backup)
        self.assertEqual(self.contents(backup), self.original)
        self.assertEqual(len(os.listdir(os.path.dirname(backup))), 1)

    def test_default_session_appends_without_forcing_last_pass_to_stop(self):
        session = RouteRecording(self.route)
        self.assertFalse(session.points[-1].stop)
        session.append(core.Waypoint(2, 0))
        session.save()
        loaded = core.load_route(self.route, force_last_stop=False)
        self.assertEqual(len(loaded), 3)
        self.assertFalse(loaded[1].stop)
        self.assertEqual(self.contents(session.backup_path), self.original)

    def test_undo_last_point_is_saved_as_reloadable_empty_route(self):
        session = RouteRecording(self.route, new=True)
        session.append(core.Waypoint(2, 3, 0, True, 'start'))
        session.save()
        session.undo()
        self.assertTrue(session.save())
        self.assertTrue(session.save(), 'exiting after undo must report the saved empty route')
        self.assertEqual(core.load_route(self.route, min_points=0), [])
        self.assertEqual(RouteRecording(self.route).points, [])
        self.assertEqual(self.contents(session.backup_path), self.original)

    def test_failed_write_does_not_replace_old_route_and_can_retry(self):
        session = RouteRecording(self.route, new=True)
        session.append(core.Waypoint(8, 9, None, True, 'start'))
        original_save = core.save_route

        def failed_write(path, points, name):
            with open(path, 'w') as stream:
                stream.write('partial write')
            raise IOError('simulated disk write failure')

        core.save_route = failed_write
        try:
            with self.assertRaises(IOError):
                session.save()
        finally:
            core.save_route = original_save
        self.assertEqual(self.contents(), self.original)
        self.assertEqual(self.contents(session.backup_path), self.original)
        self.assertTrue(session.changed)
        self.assertFalse(any(n.startswith('.route_1_') for n in os.listdir(self.directory)))
        session.save()
        self.assertEqual(core.load_route(self.route, min_points=1)[0].x, 8)

    def test_backup_failure_prevents_overwriting_route(self):
        session = RouteRecording(self.route, new=True)
        session.append(core.Waypoint(8, 9))
        with open(os.path.join(self.directory, 'backup'), 'w') as stream:
            stream.write('not a directory')
        with self.assertRaises(OSError):
            session.save()
        self.assertEqual(self.contents(), self.original)


if __name__ == '__main__':
    unittest.main()

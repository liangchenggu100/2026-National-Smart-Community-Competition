#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Camera-loop regressions without a camera, display, or ROS connection."""
import argparse
import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

import check_camera_view as view


class CameraViewTests(unittest.TestCase):
    def capture(self, visibility=-1, keys=(), headless=False, read_ok=True, continuous=False):
        with tempfile.TemporaryDirectory() as root:
            device = os.path.join(root, 'fake_video')
            with open(device, 'w'):
                pass
            now = [0.]
            saved = []
            events = []
            pending_keys = iter(keys)
            frame = mock.Mock(size=640 * 480 * 3, shape=(480, 640, 3))
            camera = mock.Mock()
            cv2 = mock.MagicMock()
            cv2.error = RuntimeError
            cv2.VideoCapture.return_value = camera
            camera.isOpened.return_value = True
            if isinstance(visibility, (list, tuple, BaseException)):
                cv2.getWindowProperty.side_effect = visibility
            else:
                cv2.getWindowProperty.return_value = visibility

            def read():
                now[0] += .1
                return (True, frame) if read_ok else (False, None)

            def save(path, image):
                self.assertIs(image, frame)
                with open(path, 'wb') as stream:
                    stream.write(b'synthetic-image')
                saved.append(path)
                events.append('save')
                return True

            camera.read.side_effect = read
            cv2.imwrite.side_effect = save
            cv2.imshow.side_effect = lambda *args: events.append('preview')
            cv2.waitKey.side_effect = lambda *args: next(pending_keys, -1)
            args = argparse.Namespace(device=device, seconds=3., headless=headless,
                                      continuous=continuous)
            with mock.patch.dict('sys.modules', {'cv2': cv2}), \
                    mock.patch.dict(os.environ, {'DISPLAY': ':test'}), \
                    mock.patch.object(view, '__file__', os.path.join(root, 'check_camera_view.py')), \
                    mock.patch.object(view.shutil, 'which', return_value=None), \
                    mock.patch.object(view.time, 'monotonic', side_effect=lambda: now[0]), \
                    mock.patch.object(view.time, 'sleep'), \
                    contextlib.redirect_stdout(io.StringIO()):
                if read_ok:
                    self.assertEqual(view.run(args), 0)
                else:
                    with self.assertRaisesRegex(RuntimeError, '连续读取失败'):
                        view.run(args)
            camera.release.assert_called_once_with()
            manifests = [os.path.join(directory, 'record.json')
                         for directory, _, files in os.walk(root) if 'record.json' in files]
            self.assertEqual(len(manifests), 1)
            with open(manifests[0]) as stream:
                record = json.load(stream)
            self.assertEqual(len(record['frames']), len(saved))
            for item in record['frames']:
                self.assertTrue(os.path.exists(item['path']))
            return record, cv2, events

    def test_gtk_visibility_minus_one_or_zero_does_not_end_capture(self):
        for value in (-1, 0):
            with self.subTest(visibility=value):
                record, cv2, _ = self.capture(visibility=value)
                self.assertEqual(record['result'], 'captured')
                self.assertGreaterEqual(len(record['frames']), 3)
                self.assertGreaterEqual(cv2.imshow.call_count, 20)

    def test_first_frame_is_saved_before_preview_and_immediate_q(self):
        record, cv2, events = self.capture(keys=(ord('q'),))
        self.assertEqual(events[:2], ['save', 'preview'])
        self.assertEqual(len(record['frames']), 1)
        self.assertLess(record['frames'][0]['elapsed_s'], .5)
        cv2.destroyAllWindows.assert_called_once_with()

    def test_window_visibility_can_warm_up_then_detect_a_real_close(self):
        record, cv2, _ = self.capture(visibility=[0, -1, 1, -1, 0])
        self.assertEqual(record['result'], 'captured')
        self.assertEqual(cv2.imshow.call_count, 5)

    def test_unsupported_visibility_query_does_not_end_capture(self):
        record, cv2, _ = self.capture(visibility=RuntimeError('unsupported property'))
        self.assertEqual(record['result'], 'captured')
        self.assertGreaterEqual(cv2.imshow.call_count, 20)

    def test_s_saves_an_extra_frame_without_waiting_for_the_next_second(self):
        record, _, _ = self.capture(keys=(-1, ord('s'), ord('q')))
        self.assertEqual(len(record['frames']), 2)
        self.assertLess(record['frames'][1]['elapsed_s'], 1.)

    def test_headless_saves_images_without_using_a_window(self):
        record, cv2, _ = self.capture(headless=True)
        self.assertGreaterEqual(len(record['frames']), 3)
        cv2.imshow.assert_not_called()
        cv2.waitKey.assert_not_called()
        cv2.destroyAllWindows.assert_not_called()

    def test_continuous_preview_passes_time_limit_and_saves_only_first_and_s(self):
        record, cv2, _ = self.capture(continuous=True,
                                     keys=([-1] * 50 + [ord('s'), ord('q')]))
        self.assertEqual(record['mode'], 'continuous_preview')
        self.assertEqual(cv2.imshow.call_count, 52)
        self.assertEqual(len(record['frames']), 2)
        self.assertGreater(record['frames'][-1]['elapsed_s'], 5.)

    def test_ctrl_c_during_continuous_preview_releases_camera(self):
        record, cv2, _ = self.capture(continuous=True, visibility=KeyboardInterrupt())
        self.assertEqual(record['result'], 'interrupted')
        self.assertEqual(len(record['frames']), 1)
        cv2.destroyAllWindows.assert_called_once_with()

    def test_failed_reads_release_camera_and_keep_error_evidence(self):
        record, _, _ = self.capture(read_ok=False)
        self.assertEqual(record['result'], 'error')
        self.assertIn('连续读取失败', record['error'])
        self.assertEqual(record['frames'], [])


if __name__ == '__main__':
    unittest.main()

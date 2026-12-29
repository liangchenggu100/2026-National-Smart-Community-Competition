# -*- coding: utf-8 -*-
"""采图回归：合成相机，不打开设备/窗口，所有图片只写临时目录。"""
import contextlib
import io
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import capture_dataset as capture
import numpy as np


class FakeCamera:
    def __init__(self, device):
        self.device = device
        self.closed = False
        self.frames = []
        self.requests = []
        self.fail_on = None

    def after(self, timestamp, timeout=.8, sequence=0):
        self.requests.append((timestamp, sequence))
        if self.fail_on == len(self.requests):
            raise RuntimeError('相机断开')
        number = len(self.frames) + 1
        frame = np.full((60, 100, 3), number * 20, dtype=np.uint8)
        meta = {'sequence': number, 'read_started': time.time(), 'received_at': time.time()}
        self.frames.append(frame.copy())
        return frame, meta

    def close(self):
        self.closed = True


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='capture_test_')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / 'datasets'
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        self.enterContext = contextlib.ExitStack()
        self.addCleanup(self.enterContext.close)
        self.enterContext.enter_context(contextlib.redirect_stdout(self.stdout))
        self.enterContext.enter_context(contextlib.redirect_stderr(self.stderr))
        self.camera = FakeCamera('/dev/video0')

    def run_capture(self, *args):
        with mock.patch.object(capture, 'LatestCamera', return_value=self.camera), \
                mock.patch.object(capture.time, 'monotonic', side_effect=itertools.count(100, .25)):
            return capture.main(['plate_1', '--output', str(self.root)] + list(args))

    def session(self):
        directories = list(capture.task_parent(self.root, 'plate_1').iterdir())
        self.assertEqual(len(directories), 1)
        return directories[0]

    def info(self, directory):
        return json.loads((directory / 'session.json').read_text(encoding='utf-8'))

    def test_task_categories_and_unknown_tags(self):
        self.assertEqual(capture.task_parent(self.root, 'street_A_part_2'),
                         self.root / '01_人偶数量/A街区/第2部分')
        self.assertEqual(capture.task_parent(self.root, 'bike_A'), self.root / '08_非机动车/A街区')
        self.assertEqual(capture.task_parent(self.root, 'bike_area'), self.root / '08_非机动车/停车区')
        self.assertEqual(capture.task_parent(self.root, 'traffic_light_2'), self.root / '09_红绿灯/第2处')
        with mock.patch.object(capture, 'LatestCamera') as camera:
            self.assertEqual(capture.main(['--list-tasks']), 0)
            with self.assertRaises(SystemExit):
                capture.main(['street_A_part_0'])
            camera.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_png_is_lossless_and_metadata_keeps_scene_and_frame(self):
        frame = np.random.RandomState(7).randint(0, 256, (48, 64, 3), dtype=np.uint8)
        meta = {'sequence': 17, 'received_at': 123.4, 'read_started': 123.3}
        session = capture.CaptureSession(self.root, 'trash', '/dev/video0', '开盖2个')
        path = session.save(frame, meta)
        session.finish('completed')
        restored = capture.cv2.imread(str(path))
        np.testing.assert_array_equal(restored, frame)
        entries = (session.directory / 'captures.jsonl').read_text(encoding='utf-8').splitlines()
        entry = json.loads(entries[0])
        self.assertEqual(entry['scene'], '开盖2个')
        self.assertEqual(entry['frame'], meta)
        self.assertEqual((entry['width'], entry['height']), (64, 48))
        self.assertEqual(session.directory / entry['image'], path)
        info = self.info(session.directory)
        self.assertEqual(info['saved_count'], 1)
        self.assertEqual(info['annotation_status'], 'unlabeled')

    def test_repeated_tag_uses_new_directory_and_preserves_existing_image(self):
        first = capture.CaptureSession(self.root, 'plate_1', '0')
        saved = first.save(np.zeros((10, 10, 3), np.uint8), {'sequence': 1})
        before = saved.read_bytes()
        first.finish('completed')
        second = capture.CaptureSession(self.root, 'plate_1', '0')
        second.save(np.ones((10, 10, 3), np.uint8), {'sequence': 2})
        second.finish('completed')
        self.assertNotEqual(first.directory, second.directory)
        self.assertEqual(saved.read_bytes(), before)

    def test_preview_saves_post_key_frame_without_preview_text(self):
        with mock.patch.dict(os.environ, {'DISPLAY': ':offline'}), \
                mock.patch.object(capture.cv2, 'namedWindow'), \
                mock.patch.object(capture.cv2, 'imshow') as show, \
                mock.patch.object(capture.cv2, 'waitKey', side_effect=[ord(' '), ord('q')]), \
                mock.patch.object(capture.cv2, 'getWindowProperty', return_value=1), \
                mock.patch.object(capture.cv2, 'destroyAllWindows') as destroy:
            self.assertEqual(self.run_capture(), 0)
        saved = next((self.session() / 'images').iterdir())
        np.testing.assert_array_equal(capture.cv2.imread(str(saved)), self.camera.frames[1])
        self.assertFalse(np.array_equal(show.call_args_list[0][0][1], self.camera.frames[0]))
        self.assertGreater(self.camera.requests[1][0], self.camera.requests[0][0])
        self.assertEqual(self.camera.requests[1][1], 1)
        self.assertTrue(self.camera.closed)
        destroy.assert_called_once()

    def test_headless_stops_at_requested_count_with_distinct_new_frames(self):
        self.assertEqual(self.run_capture('--headless', '--interval', '.5', '--count', '3',
                                          '--scene', '摆法1'), 0)
        directory = self.session()
        info = self.info(directory)
        self.assertEqual((info['status'], info['saved_count'], info['scene']), ('completed', 3, '摆法1'))
        entries = [json.loads(line) for line in (directory / 'captures.jsonl').read_text().splitlines()]
        sequences = [entry['frame']['sequence'] for entry in entries]
        self.assertEqual(len(set(sequences)), 3)
        self.assertGreater(sequences[0], 1)
        self.assertEqual(len(list((directory / 'images').iterdir())), 3)
        self.assertTrue(self.camera.closed)

    @contextlib.contextmanager
    def preview(self, keys, visibility=1):
        with mock.patch.dict(os.environ, {'DISPLAY': ':offline'}), \
                mock.patch.object(capture.cv2, 'namedWindow'), \
                mock.patch.object(capture.cv2, 'imshow') as show, \
                mock.patch.object(capture.cv2, 'waitKey', side_effect=keys) as key_reader, \
                mock.patch.object(capture.cv2, 'getWindowProperty', return_value=visibility) as properties, \
                mock.patch.object(capture.cv2, 'destroyAllWindows'):
            yield show, key_reader, properties

    def test_unsupported_window_properties_do_not_close_preview(self):
        for visibility in (0, -1):
            with self.subTest(visibility=visibility), \
                    self.preview([-1, -1, ord('q')], visibility) as (_, keys, properties):
                self.assertEqual(self.run_capture(), 0)
            self.assertEqual(keys.call_count, 3)
            properties.assert_not_called()

    def test_preview_read_timeout_recovers_without_closing_or_losing_saved_image(self):
        self.camera.fail_on = 3
        with self.preview([ord('s'), -1, ord('q')]) as (show, _, _):
            self.assertEqual(self.run_capture(), 0)
        directory = self.session()
        info = self.info(directory)
        self.assertEqual((info['status'], info['saved_count']), ('completed', 1))
        self.assertIn('预览保持打开', self.stdout.getvalue())
        self.assertGreaterEqual(len(self.camera.frames), 3)
        self.assertEqual(show.call_count, 3)
        self.assertTrue(self.camera.closed)

    def test_failed_snapshot_skips_stale_frame_and_later_s_key_still_saves(self):
        self.camera.fail_on = 2
        with self.preview([ord('s'), ord('S'), ord('q')]):
            self.assertEqual(self.run_capture(), 0)
        directory = self.session()
        info = self.info(directory)
        self.assertEqual((info['status'], info['saved_count']), ('completed', 1))
        image = next((directory / 'images').iterdir())
        np.testing.assert_array_equal(capture.cv2.imread(str(image)), self.camera.frames[2])
        self.assertIn('本次未保存', self.stdout.getvalue())

    def test_preview_stays_responsive_during_repeated_frame_timeouts_until_q(self):
        initial = (np.zeros((60, 100, 3), np.uint8), {'sequence': 1})
        with mock.patch.object(self.camera, 'after', side_effect=[initial] + [RuntimeError('无新帧')] * 3), \
                self.preview([-1, -1, -1, ord('q')]) as (_, keys, _):
            self.assertEqual(self.run_capture(), 0)
        self.assertEqual(keys.call_count, 4)
        self.assertEqual(self.info(self.session())['saved_count'], 0)
        self.assertEqual(self.stdout.getvalue().count('预览保持打开'), 1)
        self.assertTrue(self.camera.closed)

    def test_camera_open_failure_does_not_create_empty_dataset(self):
        with mock.patch.object(capture, 'LatestCamera', side_effect=RuntimeError('打不开相机')):
            self.assertEqual(capture.main(['plate_1', '--output', str(self.root),
                                           '--headless', '--interval', '1', '--count', '2']), 1)
        self.assertFalse(self.root.exists())

    def test_disconnect_keeps_saved_picture_and_records_failure(self):
        self.camera.fail_on = 3
        self.assertEqual(self.run_capture('--headless', '--interval', '1', '--count', '2'), 1)
        directory = self.session()
        info = self.info(directory)
        self.assertEqual((info['status'], info['saved_count']), ('failed', 1))
        self.assertIn('相机断开', info['reason'])
        self.assertEqual(len(list((directory / 'images').iterdir())), 1)
        self.assertTrue(self.camera.closed)

    def test_interruption_records_partial_session(self):
        frame = np.zeros((10, 10, 3), np.uint8)
        with mock.patch.object(self.camera, 'after', side_effect=[(frame, {'sequence': 1}), KeyboardInterrupt()]):
            self.assertEqual(self.run_capture('--headless', '--interval', '1', '--count', '2'), 0)
        info = self.info(self.session())
        self.assertEqual((info['status'], info['saved_count']), ('interrupted', 0))
        self.assertTrue(self.camera.closed)

    def test_invalid_arguments_fail_before_opening_camera(self):
        cases = [
            ['plate_1', '--headless'],
            ['plate_1', '--headless', '--interval', '1'],
            ['plate_1', '--interval', 'nan'],
            ['plate_1', '--interval', 'inf'],
            ['plate_1', '--interval', '.1'],
            ['plate_1', '--count', '-1'],
            ['../bad'],
        ]
        with mock.patch.object(capture, 'LatestCamera') as camera:
            for args in cases:
                with self.subTest(args=args), self.assertRaises(SystemExit) as stopped:
                    capture.main(args + ['--output', str(self.root)])
                self.assertEqual(stopped.exception.code, 2)
            camera.assert_not_called()
        self.assertFalse(self.root.exists())


if __name__ == '__main__':
    unittest.main()

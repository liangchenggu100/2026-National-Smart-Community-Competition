# -*- coding: utf-8 -*-
"""独立Python3视觉进程：合成场景、无牌/无效区分与主控磁盘接口。"""
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import cv2
import numpy as np

from mission_io import RunStore, read_json
from mission_sign import SignSelector, load_sign_config
from sign_detector import SignDetector
import sign_live


class DetectorTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(2)
        temporary = tempfile.TemporaryDirectory(prefix='sign_detector_test_')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = load_sign_config(str(SCRIPTS.parent / 'config' / 'sign.yaml'), require_enabled=False)
        self.detector = SignDetector(self.config)
        self.background = np.random.RandomState(47).randint(25, 220, (480, 640, 3)).astype(np.uint8)
        reference = cv2.imread(self.config['template'])
        self.positive = self.background.copy()
        h, w = reference.shape[:2]
        self.positive[100:100 + h, 230:230 + w] = reference

    def enabled_config(self):
        config = dict(self.config, enabled=True)
        path = self.root / 'enabled.yaml'
        path.write_text(json.dumps(config), encoding='utf-8')
        return str(path)

    def test_reference_is_located_in_a_larger_scene_and_background_is_absent(self):
        result = self.detector.classify(self.positive)
        self.assertEqual(result['state'], 'present')
        x1, y1, x2, y2 = result['bbox']
        self.assertLess(abs(x1 - 230), 8)
        self.assertLess(abs(y1 - 100), 8)
        self.assertGreater(x2 - x1, 150)
        self.assertGreater(y2 - y1, 150)
        self.assertEqual(self.detector.classify(self.background)['state'], 'absent')

    def test_invalid_low_texture_or_bad_exposure_is_unknown_rather_than_absent(self):
        for frame in (None, np.zeros((480, 640, 3), np.uint8),
                      np.full((480, 640, 3), 255, np.uint8),
                      np.full((480, 640, 3), 100, np.uint8),
                      np.zeros((200, 300, 3), np.uint8), np.zeros((480, 640), np.uint8)):
            self.assertEqual(self.detector.classify(frame)['state'], 'unknown')

    def test_changed_template_is_rejected(self):
        config = copy.deepcopy(self.config)
        config['template_sha256'] = 'bad'
        with self.assertRaises(ValueError):
            SignDetector(config)
        path = self.root / 'changed.yaml'
        path.write_text(json.dumps(config), encoding='utf-8')
        with self.assertRaises(ValueError):
            load_sign_config(str(path), require_enabled=False)

    def test_live_route_one_requires_consecutive_distinct_fresh_frames(self):
        decision = sign_live.LiveDecision()
        present = self.detector.classify(self.positive)
        for sequence, expected in [(1, '未识别'), (2, '未识别'), (3, '路线1')]:
            self.assertEqual(decision.update(present, sequence, 100, 100.1)['text'], expected)
        self.assertEqual(decision.update(present, 3, 100, 100.1)['text'], '未识别')
        self.assertEqual(decision.update(present, 4, 90, 100)['text'], '未识别')
        for sequence in (5, 6, 7):
            decision.update(present, sequence, 100, 100.1)
        self.assertEqual(decision.update({'state': 'absent'}, 8, 100, 100.1)['text'], '未识别')
        self.assertEqual(decision.update({'state': 'unknown'}, 9, 100, 100.1)['text'], '未识别')

    def test_live_monitor_clears_stale_or_failed_route_one(self):
        status = {'status': 'running', 'text': '路线1', 'fresh': True, 'updated_at': 100}
        self.assertEqual(sign_live.visible_text(status, 100.1), '路线1')
        self.assertEqual(sign_live.visible_text(status, 102), '未识别')
        for state in ('starting', 'stopped', 'failed'):
            self.assertEqual(sign_live.visible_text(dict(status, status=state), 100.1), '未识别')
        self.assertEqual(sign_live.visible_text(dict(status, fresh=False), 100.1), '未识别')

    def test_live_camera_uses_one_reader_saves_evidence_and_stops_cleanly(self):
        frame = self.positive

        class Camera:
            sequence, closed = 0, False
            def after(self, *_, **kwargs):
                self.sequence += 1
                if self.sequence == 4:
                    raise RuntimeError('无新帧')
                return frame.copy(), {'sequence': self.sequence, 'received_at': time.time(),
                                      'read_started': time.time()}
            def close(self):
                self.closed = True

        state = self.root / 'live_status.json'
        args = type('Args', (), {'config': str(SCRIPTS.parent / 'config' / 'sign.yaml'),
                                'camera': 'fake', 'state': str(state)})()
        camera = Camera()
        output = io.StringIO()
        with mock.patch.object(sign_live, 'LatestCamera', return_value=camera) as reader, \
                mock.patch.object(cv2, 'namedWindow'), mock.patch.object(cv2, 'imshow'), \
                mock.patch.object(cv2, 'destroyAllWindows'), \
                mock.patch.object(cv2, 'waitKey', side_effect=[-1, -1, ord('s'), ord('q')]), \
                redirect_stdout(output):
            self.assertEqual(sign_live.camera_test(args), 0)
        reader.assert_called_once_with('fake')
        self.assertTrue(camera.closed)
        self.assertIn('路线1', output.getvalue())
        self.assertEqual(len(list(self.root.glob('*_raw.png'))), 1)
        self.assertEqual(read_json(str(state))['status'], 'stopped')
        self.assertEqual(read_json(str(state))['text'], '未识别')

    def select(self, frame):
        class Camera:
            sequence = 0
            def after(self, stopped_at, **_):
                self.sequence += 1
                now = max(time.time(), stopped_at + .001)
                return frame.copy(), {'sequence': self.sequence,
                                      'read_started': now, 'received_at': now}
        store = RunStore.create(str(self.root), 'offline.yaml')
        result = SignSelector(self.enabled_config())(Camera(), store, time.time(), lambda: None)
        self.assertEqual(len(list(Path(store.path('raw')).glob('*.jpg'))), 5)
        self.assertEqual(len(list(Path(store.path('annotated')).glob('*.jpg'))), 5)
        self.assertEqual(len(read_json(store.path('sign_result.json'))['frames']), 5)
        self.assertFalse(read_json(store.results_path)['jobs'])
        return result

    def test_python_three_worker_returns_present_with_fresh_frame_evidence(self):
        self.assertIs(self.select(self.positive), True)

    def test_python_three_worker_returns_absent_with_fresh_frame_evidence(self):
        self.assertIs(self.select(self.background), False)

    def test_python_three_worker_keeps_invalid_images_out_of_route_two(self):
        with self.assertRaises(RuntimeError):
            self.select(np.zeros((480, 640, 3), np.uint8))


if __name__ == '__main__':
    unittest.main()

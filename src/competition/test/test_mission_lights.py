# -*- coding: utf-8 -*-
"""红绿灯灯箱和放行回归；真实图像夹具仅使用 2026-11-26 及之后的样本。"""
from __future__ import division, print_function
import os
import sys
import time
import unittest
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
import mission_lights as L

FIELD_1 = {'roi': [222, 92, 298, 78], 'frame_size': [640, 480],
           'axis': 'horizontal', 'order': ['red', 'yellow', 'green']}
FIELD_2 = dict(FIELD_1, roi=[138, 2, 438, 114])
CFG = FIELD_1
FRAME = cv2.imread(os.path.join(HERE, 'fixtures', 'traffic_light_1_red_20261127_raw.jpg'))


def field_frame(name, annotated=False):
    frame = cv2.imread(os.path.join(HERE, 'fixtures', name))
    if frame is None:
        raise AssertionError('Missing real camera fixture: ' + name)
    # 结果图只裁掉58像素标题栏；保留原来的黄框/文字，不修补或涂掉像素。
    return frame[58:] if annotated else frame


class LightTests(unittest.TestCase):
    def test_post_20261126_field_red_with_current_roi(self):
        self.assertEqual(L.classify(FRAME, CFG), 'red')

    def test_mirrored_is_green(self):
        x, y, w, h = CFG['roi']
        self.assertEqual(L.classify(cv2.flip(FRAME, 1), dict(CFG, roi=[640 - x - w, y, w, h])), 'green')

    def test_box_shift(self):
        for dx in (-40, -30, 30, 40):
            self.assertEqual(L.classify(FRAME, dict(CFG, roi=[CFG['roi'][0] + dx] + CFG['roi'][1:])), 'red')

    def test_route1_second_light_uses_route_box(self):
        # 11-27 18:25 路线1：2号灯停点比路线2远72cm，路线2的框判未识别，路线1专用框判绿
        frame = field_frame('traffic_light_2_route1_green_20261127_182500.jpg')
        item = dict(FIELD_2, routes={'1': dict(FIELD_2, roi=[88, 63, 344, 90])})
        self.assertNotEqual(L.classify(frame, L.light_config(item, 2)), 'green')
        self.assertEqual(L.classify(frame, L.light_config(item, 1)), 'green')
        self.assertEqual(L.light_config(item, None)['roi'], FIELD_2['roi'])

    def test_load_rejects_bad_route_box(self):
        import json, tempfile
        bad = {'lights': {'traffic_light_2': dict(FIELD_2, routes={'1': dict(FIELD_2, roi=[600, 0, 100, 50])})}}
        with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as stream:
            json.dump(bad, stream)
        try:
            with self.assertRaises(ValueError):
                L.load_lights(stream.name, ['traffic_light_2'])
        finally:
            os.remove(stream.name)

    def test_single_fresh_green_frame_releases_immediately(self):
        class Cam(object):
            def __init__(self, n):
                self.n, self.limit = 0, n
            def after(self, started, timeout=0.3, sequence=0):
                if self.n >= self.limit:
                    time.sleep(timeout)
                    raise RuntimeError('no frame')
                self.n += 1
                return FRAME, {'sequence': self.n}

        class Store(object):
            def save_frame(self, *a, **k):
                return 'x.jpg'
            def event(self, *a, **k):
                pass

        class Speech(object):
            def say(self, *a, **k):
                pass

        def run(colors):
            seq = iter(colors)
            original, original_annotate = L.classify, L.annotate_light
            L.classify = lambda frame, config: next(seq)
            L.annotate_light = lambda frame, config, tag='', status='': (frame, 'x')
            try:
                cam = Cam(len(colors))
                ok = L.wait_green('traffic_light_2', FIELD_2, cam, Store(), Speech(), lambda: None,
                                  timeout=0.12, say=lambda text: None)
                return ok, cam.n
            finally:
                L.classify, L.annotate_light = original, original_annotate
        # 第一个新鲜帧判绿就立即放行，后面的帧不能再被消费。
        self.assertEqual(run(['green', 'red', 'yellow']), (True, 1))
        # 红灯后收到一个新鲜绿灯帧时，也在该帧立即放行。
        self.assertEqual(run(['red', 'green', 'yellow']), (True, 2))
        # 红、黄、未识别帧本身均不能放行；超时后的既有处理由巡航端维持。
        self.assertFalse(run(['red'])[0])
        self.assertFalse(run(['yellow'])[0])
        self.assertFalse(run(['unknown'])[0])

    def test_template_follows_shifted_housing_for_all_colors(self):
        # 11-27：用户手框灯箱 → 样板跟住停车偏差；灯珠不参与比较，红/黄/绿都能对上
        import shutil, tempfile
        folder, old = tempfile.mkdtemp(), L.TEMPLATE_DIR
        L.TEMPLATE_DIR = folder
        try:
            src = os.path.join(HERE, 'fixtures', 'traffic_light_2_route1_green_20261127_182500.jpg')
            shutil.copy(src, os.path.join(folder, 't.png'))
            cfg = dict(FIELD_2, roi=[88, 63, 344, 90], template='t.png')
            frame = cv2.imread(src)
            for dx, dy, scale in ((0, 0, 1.0), (-40, 0, 1.0), (40, 10, 1.0), (0, 0, 0.85), (-50, 15, 0.9)):
                M = np.float32([[scale, 0, dx + (1 - scale) * 320], [0, scale, dy + (1 - scale) * 240]])
                moved = cv2.warpAffine(frame, M, (640, 480), borderValue=(230, 230, 230))
                box = L.match_housing(moved, cfg)
                self.assertIsNotNone(box)
                self.assertLess(abs(box[0] - (88 * scale + dx + (1 - scale) * 320)), 8)
                self.assertEqual(L.classify(moved, cfg), 'green')
            self.assertIsNone(L.match_housing(np.full((480, 640, 3), 230, np.uint8), cfg))
            # 1号灯红灯帧：用绿灯时的样板也能对上（灯珠不参与比较）
            red = field_frame('traffic_light_1_red_20261127_raw.jpg')
            green_src = os.path.join(HERE, 'fixtures', 'traffic_light_1_green_20261127_annotated.jpg')
            cv2.imwrite(os.path.join(folder, 'g.png'), cv2.imread(green_src)[58:])
            cfg1 = dict(FIELD_1, template='g.png')
            self.assertIsNotNone(L.match_housing(red, cfg1))
            self.assertEqual(L.classify(red, cfg1), 'red')
        finally:
            L.TEMPLATE_DIR = old
            L._templates.clear()
            shutil.rmtree(folder)

    def test_no_light(self):
        self.assertEqual(L.classify(np.full((480, 640, 3), 230, np.uint8), CFG), 'unknown')

    def test_field_red_next_to_monitor_and_dark_floor(self):
        frame = field_frame('traffic_light_1_red_20261127_annotated.jpg', annotated=True)
        self.assertEqual(L.classify(frame, FIELD_1), 'red')
        self.assertEqual(L.annotate_light(frame, FIELD_1, 'traffic_light_1')[1], 'red')

    def test_field_green_outside_previous_calibration(self):
        frame = field_frame('traffic_light_1_green_20261127_annotated.jpg', annotated=True)
        self.assertEqual(L.classify(frame, FIELD_1), 'green')
        self.assertEqual(L.annotate_light(frame, FIELD_1, 'traffic_light_1')[1], 'green')

    def test_raw_field_green_at_second_light(self):
        frame = field_frame('traffic_light_2_green_20261127_raw.jpg')
        self.assertEqual(L.classify(frame, FIELD_2), 'green')

    def test_bright_panel_border_does_not_change_red_to_green(self):
        frame = field_frame('traffic_light_1_red_20261127_raw.jpg')
        x, y, width, height = FIELD_1['roi']
        frame[y:y + height, x + width - 7:x + width] = 255
        self.assertEqual(L.classify(frame, FIELD_1), 'red')

    def test_unlit_field_panel_is_not_green(self):
        frame = np.full((480, 640, 3), 230, np.uint8)
        x, y, width, height = FIELD_1['roi']
        frame[y:y + height, x:x + width] = 20
        self.assertEqual(L.classify(frame, FIELD_1), 'unknown')


if __name__ == '__main__':
    unittest.main()

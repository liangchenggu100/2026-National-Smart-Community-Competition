# -*- coding: utf-8 -*-
"""亮度法找电表屏幕：合成画面 + 现有人工标注图（存在时）。"""
import glob
import json
import unittest

import cv2
import numpy as np

import electric_screen_bright as bright


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


class BrightScreenTests(unittest.TestCase):
    def test_synthetic_panel_on_dark_stand(self):
        frame = np.full((480, 640, 3), 120, np.uint8)
        frame[200:480, 280:400] = 10               # 黑色表座
        frame[210:270, 290:390] = 235              # 白色面板
        cv2.putText(frame, '88.8', (295, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (40, 40, 40), 2)
        box = bright.find_digit_row(frame)
        self.assertIsNotNone(box)
        self.assertGreater(iou(box, [290, 210, 390, 254]), 0.8)

    def test_bright_wall_without_dark_stand_is_rejected(self):
        frame = np.full((480, 640, 3), 120, np.uint8)
        frame[210:270, 290:390] = 235
        self.assertIsNone(bright.find_digit_row(frame))

    def test_labeled_images(self):
        files = sorted(glob.glob('electric_labels/*/annotations.json'))
        if not files:
            self.skipTest('no labels')
        total = hit = 0
        for path in files:
            data = json.load(open(path))
            for name, item in data['images'].items():
                if item['status'] != 'labeled':
                    continue
                frame = cv2.imread(data['source'] + '/' + name)
                if frame is None:
                    continue
                total += 1
                box = bright.find_digit_row(frame)
                hit += box is not None and iou(box, item['bbox_px']) >= 0.5
        self.assertEqual(hit, total)


if __name__ == '__main__':
    unittest.main()

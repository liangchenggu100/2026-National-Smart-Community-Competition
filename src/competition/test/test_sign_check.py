# -*- coding: utf-8 -*-
"""禁行牌（巡航内）：比赛距离实拍帧判有牌、其他任务帧不误报、结果图可生成；红绿灯结果图。"""
from __future__ import division, print_function
import os
import sys
import unittest
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
import sign_check
import mission_lights

SIGN = cv2.imread(os.path.join(HERE, 'fixtures', 'sign_far_20261123.jpg'))
LIGHT = cv2.imread(os.path.join(HERE, 'fixtures', 'traffic_light_1_red_20261123.jpg'))
CFG = {'roi': [214, 79, 293, 118], 'frame_size': [640, 480], 'axis': 'vertical', 'order': ['red', 'yellow', 'green']}


class SignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checker = sign_check.SignChecker()

    def test_far_sign_found_by_shape(self):
        found, results, best = self.checker.decide([SIGN, SIGN, SIGN])
        self.assertTrue(found)
        self.assertEqual(results[best]['method'], 'shape')

    def test_red_traffic_light_and_blank_are_not_sign(self):
        self.assertFalse(self.checker.decide([LIGHT, LIGHT, LIGHT])[0])
        blank = np.full((480, 640, 3), 200, np.uint8)
        self.assertFalse(self.checker.decide([blank])[0])

    def test_result_images(self):
        found, results, best = self.checker.decide([SIGN])
        image = sign_check.annotate(SIGN, results[best], found, u'1/1')
        self.assertGreater(image.shape[0], 480)
        light, color = mission_lights.annotate_light(LIGHT, CFG, 'traffic_light_1', u'test')
        self.assertEqual(color, 'red')
        self.assertGreater(light.shape[0], 480)


if __name__ == '__main__':
    unittest.main()

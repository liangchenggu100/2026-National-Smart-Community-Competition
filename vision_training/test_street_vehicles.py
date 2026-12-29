# -*- coding: utf-8 -*-
import unittest
import numpy as np
import street_vehicles as S


class StreetTests(unittest.TestCase):
    def test_sentence_format(self):
        self.assertEqual(S.sentence({'A1': 1, 'A2': 0, 'A3': 1, 'B1': 0, 'B2': 0, 'B3': 0}),
                         'A街区有2辆非机动车违停，B街区无违停')
        self.assertEqual(S.sentence({'B2': 1}, dict(normal=2, fallen=1)),
                         'A街区无违停，B街区有1辆非机动车违停，停车区内非机动车正常2辆，倒伏1辆')

    def test_vote_ties_prefer_fewer(self):
        self.assertEqual(S.vote([1, 1, 0, 1, 0]), 1)
        self.assertEqual(S.vote([1, 0]), 0)

    def test_street_candidate_keeps_narrow_bikes_and_exposes_duplicates(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        objects = [dict(label='non_motor_vehicle', confidence=.9, bbox=[100, 200, 180, 460]),
                   dict(label='non_motor_vehicle', confidence=.8, bbox=[300, 380, 450, 470])]
        self.assertEqual(S.counted_objects(dict(task='bike_presence', detections=objects), frame), objects)

    def test_background_vehicle_ignored(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        result = dict(detections=[dict(bbox=[300, 150, 360, 200], confidence=.9),     # 远处
                                  dict(bbox=[200, 220, 260, 460], confidence=.95),    # 竖的：人偶
                                  dict(bbox=[150, 380, 450, 470], confidence=.8),     # 人偶面前横车
                                  dict(bbox=[160, 390, 300, 470], confidence=.7)])    # 同一辆车的半框
        keep = S.foreground(result, frame)
        self.assertEqual([o['bbox'] for o in keep], [[150, 380, 450, 470]])


if __name__ == '__main__':
    unittest.main()

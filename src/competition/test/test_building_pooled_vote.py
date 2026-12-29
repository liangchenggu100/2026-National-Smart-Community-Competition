# -*- coding: utf-8 -*-
"""楼名合并投票（11-25）：各帧单独未通过时，整帧+裁剪读数合并；不能放过分歧大的情况。"""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from task_worker import TaskWorker


def frame(main, score, *crops):
    return {'name_reading': {'candidate': main, 'score': score,
                             'crop_checks': [{'candidate': c, 'score': s} for c, s in crops]}}


class PooledVoteTests(unittest.TestCase):
    def test_field_a_building_huaxin(self):
        # 01:12 实车：华鑫三帧各被一个裁剪读成华庭
        results = [frame('华庭大厦', .89, ('华鑫大厦', .83), ('华鑫大厦', .87)),
                   frame('华鑫大厦', .65, ('华鑫大厦', 1.0), ('华鑫大厦', 1.0)),
                   frame('华鑫大厦', .91, ('华鑫大厦', .71), ('华庭大厦', .55))]
        name, frames, mean = TaskWorker._pooled_name_vote(results)
        self.assertEqual(name, '华鑫大厦')
        self.assertEqual(frames, [0, 1, 2])

    def test_split_reads_stay_unrecognized(self):
        results = [frame('华庭大厦', .9, ('华庭大厦', .8), ('华鑫大厦', .8)),
                   frame('华鑫大厦', .9, ('华鑫大厦', .8), ('华庭大厦', .8))]
        self.assertIsNone(TaskWorker._pooled_name_vote(results))

    def test_single_frame_is_not_enough(self):
        results = [frame('华鑫大厦', .99, ('华鑫大厦', .99), ('华鑫大厦', .99)), {'name_reading': None}]
        self.assertIsNone(TaskWorker._pooled_name_vote(results))


if __name__ == '__main__':
    unittest.main()

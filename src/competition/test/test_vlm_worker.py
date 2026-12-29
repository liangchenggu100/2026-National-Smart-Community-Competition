# -*- coding: utf-8 -*-
"""Python3 worker 回归；伪造网络响应，不访问云端或使用真实密钥。"""
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'scripts')))
from mission_io import RunStore
from vlm_worker import parse_answer, recognize


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='vlm_test_')
        self.store = RunStore.create(self.root, 'offline.yaml')
        image = self.store.save_frame('plate', np.zeros((480, 640, 3), np.uint8))
        self.job = {'id': '001_plate_1', 'tag': 'plate_1', 'image': image, 'captured_at': time.time()}
        self.task = {'prompt': '测试', 'required_fields': ['number'],
                     'speech': '{tag}车牌为{number}', 'require_boxes': True}
        self.config = {'tasks': {'plate': self.task}}
        self.old_key = os.environ.get('SILICONFLOW_API_KEY')
        os.environ['SILICONFLOW_API_KEY'] = 'offline-test-unused'
        self.answer = {'recognized': True, 'data': {'number': '冀A12345'},
                       'boxes': [{'label': '车牌', 'bbox_2d': [30, 40, 120, 80]}]}

    def tearDown(self):
        if self.old_key is None:
            os.environ.pop('SILICONFLOW_API_KEY', None)
        else:
            os.environ['SILICONFLOW_API_KEY'] = self.old_key
        shutil.rmtree(self.root)

    def test_valid_json_draws_boxes_and_generates_speech_from_fields(self):
        result = recognize(self.job, self.store, self.config,
                           request=lambda *_: json.dumps(self.answer))
        self.assertEqual(result['status'], 'ok')
        self.assertIn('冀A12345', result['speech'])
        self.assertTrue(os.path.isfile(self.store.path(result['annotated'])))
        self.assertEqual(result['attempts'], 1)

    def test_invalid_answer_retries_once_then_records_unknown(self):
        calls = []
        def response(*_):
            calls.append(1)
            return '不是 JSON'
        result = recognize(self.job, self.store, self.config, request=response)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result['status'], 'failed')
        self.assertNotIn('data', result)
        self.assertIn('未识别', result['speech'])

    def test_missing_fields_out_of_bounds_and_unrecognized_do_not_pass(self):
        answers = [dict(self.answer, data={}), dict(self.answer, boxes=[]),
                   dict(self.answer, boxes=[{'label': 'plate', 'bbox_2d': [0, 0, 900, 500]}])]
        for answer in answers:
            with self.assertRaises(ValueError):
                parse_answer(json.dumps(answer), 640, 480, self.task)
        self.assertIsNone(parse_answer('{"recognized":false}', 640, 480, self.task))

    def test_missing_key_or_unconfigured_task_never_calls_network(self):
        def forbidden(*_):
            self.fail('不应调用网络')
        os.environ.pop('SILICONFLOW_API_KEY', None)
        result = recognize(self.job, self.store, self.config, request=forbidden)
        self.assertEqual(result['attempts'], 0)
        result = recognize(self.job, self.store, {'tasks': {}}, request=forbidden)
        self.assertEqual(result['status'], 'failed')


if __name__ == '__main__':
    unittest.main()

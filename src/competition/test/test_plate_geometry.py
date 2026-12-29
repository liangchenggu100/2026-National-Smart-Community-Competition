"""Replay archived field photos and, when supplied, the new-plate ZIP."""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest import mock
from zipfile import ZipFile

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'plate_training'))
sys.path.insert(0, str(ROOT / 'src/competition/scripts'))
import plate_candidate
import live_plate
import test_plate as plate_test
from plate_detector import box_iou
from task_worker import TaskWorker


RUNS = ROOT / 'src/competition/runs'
REPLAY = {
    '20261127_131331': {
        '012_plate_1': (118, 224, 248, 268),
        '013_plate_2': (245, 220, 384, 265),
        '015_plate_3': (273, 219, 392, 266),
    },
    '20261127_182500': {
        '012_plate_1': None,
        '013_plate_2': (84, 207, 225, 254),
        '015_plate_3': (285, 213, 429, 263),
    },
}
OCR_PLATES = {
    ('20261127_131331', '012_plate_1'): '鲁Q38M77',
    ('20261127_131331', '013_plate_2'): '鲁V8V991',
    ('20261127_182500', '015_plate_3'): '甘B29K1Z',
}
BLUE_PLATES = {
    ('20261127_131331', '015_plate_3'): '琼N374J4',
    ('20261127_182500', '013_plate_2'): '甘U2492K',
}
ZIP_BASELINE = ROOT / 'plate_training/field_checks/20261128_new_plate_zip/report.json'


class PlateGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        cls.reader = torch.jit.load(str(plate_candidate.MODEL), map_location='cpu').eval()

    def read(self, path):
        image = cv2.imread(str(path))
        self.assertIsNotNone(image, str(path))
        return image

    def worker(self):
        worker = TaskWorker.__new__(TaskWorker)
        worker.models = {'plate': {'module': plate_candidate, 'model': self.reader}}
        worker.staged_images = {}
        return worker

    def test_candidate_vote_prefers_complete_read_and_retains_partial_ocr(self):
        vote = plate_candidate.vote_readings(['鲁Q38', '鲁Q38', '京A12345'])
        self.assertEqual(vote['reading'], '京A12345')
        self.assertEqual(vote['votes'], 1)
        self.assertTrue(vote['complete'])
        partial = plate_candidate.candidate_reading({'ocr': {
            'selected_province': {'character': '鲁', 'score': .12},
            'latin_ocr_normalized': 'Q38', 'latin_ocr_last_six': None}})
        self.assertEqual(partial, '鲁Q38')
        self.assertEqual(plate_test.hybrid_candidate({
            'selected_province': {'character': '鲁', 'score': .12},
            'latin_ocr_normalized': 'Q38', 'latin_ocr_last_six': None}), '鲁Q38')

    def test_live_preview_uses_low_confidence_candidates_and_shared_vote(self):
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        row = {'plate': None, 'candidate': '鲁Q38', 'bbox': [5, 5, 100, 40],
               'scores': [.1] * 7, 'reason': '字符置信度偏低'}
        with mock.patch.object(plate_candidate, 'analyze', return_value=row):
            result = live_plate.recognize(frame, self.reader)
        self.assertEqual(result['output_candidate'], '鲁Q38')
        self.assertFalse(result['confidence_passed'])
        recent = [('鲁Q38', frame, result), ('鲁Q38', frame, result),
                  ('鲁Q3', frame, result), (None, frame, result)]
        summary = live_plate.summarize_readings(recent)
        self.assertEqual(summary['vote']['reading'], '鲁Q38')
        self.assertEqual(summary['vote']['votes'], 2)
        self.assertEqual(summary['selected'][0], '鲁Q38')

    def test_single_frame_test_command_uses_formal_reader_candidate(self):
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        reading = {'plate': None, 'candidate': '鲁Q38', 'bbox': [5, 5, 100, 40],
                   'scores': [.1] * 7, 'reason': '字符置信度偏低'}
        with mock.patch.object(plate_candidate, 'analyze', return_value=reading):
            result, crop = plate_test.analyze_candidate_frame(frame, 'camera')
        self.assertEqual(result['output_candidate'], '鲁Q38')
        self.assertEqual(result['status'], 'candidate')
        self.assertFalse(result['confidence_passed'])
        self.assertEqual(crop.shape[:2], (35, 95))

    def test_low_confidence_plate_summary_remains_a_candidate(self):
        self.assertEqual(TaskWorker._plate_sentence(1, '京A12345', False),
                         '1号停车场车牌候选为京A12345')
        self.assertEqual(TaskWorker._plate_sentence(1, '京A12345', True),
                         '1号停车场车牌号为京A12345')

    def test_located_ocr_partial_read_is_retained(self):
        image = np.zeros((80, 160, 3), dtype=np.uint8)
        with mock.patch.object(plate_candidate, 'first_character_candidate',
                               return_value=[{'character': '苏', 'score': .12}]), \
                mock.patch.object(plate_candidate, 'province_model', return_value=object()), \
                mock.patch.object(plate_candidate, 'ocr_latin_suffix', return_value=('Q38', 4)):
            result = plate_candidate.read_located_plate(image, (0, 0, 160, 80))
        self.assertIsNone(result['plate'])
        self.assertEqual(result['candidate'], '苏Q38')

    def test_mission_replays_full_signs_and_rejects_clipped_sign(self):
        for run, groups in REPLAY.items():
            for group, truth in groups.items():
                paths = sorted((RUNS / run / 'raw').glob(group + '_*.jpg'))
                self.assertEqual(len(paths), 5)
                plate_key = (run, group)
                expected = BLUE_PLATES.get(plate_key) or OCR_PLATES.get(plate_key)
                method = 'blue_priority' if plate_key in BLUE_PLATES else 'province_tesseract'
                tag = group.split('_', 1)[1]
                worker = self.worker()
                result = worker._recognize({'tag': tag, 'id': group},
                                           [(path.name, self.read(path)) for path in paths])
                with self.subTest(run=run, group=group):
                    data = result['data']
                    self.assertEqual(len(data['frames']), 5)
                    if truth is None:
                        self.assertIsNone(data['plate_number'])
                        self.assertEqual(worker._broadcast_lines(tag, result), [])
                    elif expected:
                        self.assertEqual(data['plate_number'], expected)
                        sentence = '%s号停车场车牌号为%s' % (tag[-1], expected)
                        self.assertEqual(worker._broadcast_lines(tag, result), [sentence])
                    for record in data['frames']:
                        if truth is None:
                            self.assertIsNone(record['plate_detection'])
                            self.assertIsNone(record['final_plate'])
                            self.assertIsNone(record['method'])
                            continue
                        self.assertGreaterEqual(box_iou(record['plate_detection']['bbox_xyxy'], truth), .70)
                        self.assertEqual(record['method'], method)
                        if expected:
                            self.assertEqual(record['final_plate'], expected)

    def test_one_complete_ocr_frame_is_output(self):
        path = RUNS / '20261127_131331/raw/012_plate_1_0.jpg'
        worker = self.worker()
        result = worker._recognize({'tag': 'plate_1', 'id': '012_plate_1'}, [(path.name, self.read(path))])
        self.assertEqual(result['data']['frames'][0]['final_plate'], '鲁Q38M77')
        self.assertEqual(result['data']['plate_number'], '鲁Q38M77')
        self.assertEqual(worker._broadcast_lines('plate_1', result), ['1号停车场车牌号为鲁Q38M77'])

    def test_ocr_timeout_or_overlong_text_does_not_erase_box_or_guess(self):
        image = self.read(RUNS / '20261127_131331/raw/012_plate_1_0.jpg')
        for options in ({'side_effect': RuntimeError('英数字OCR超时')}, {'return_value': ('HQ38M77', 100)}):
            with self.subTest(options=options), mock.patch.object(plate_candidate, 'ocr_latin_suffix', **options):
                result = plate_candidate.analyze(image, self.reader)
                self.assertIsNotNone(result['bbox'])
                self.assertIsNone(result['plate'])
                self.assertIn('OCR', result['reason'])

    def test_blue_priority_does_not_require_ocr_to_override_black(self):
        image = self.read(RUNS / '20261127_131331/raw/015_plate_3_0.jpg')
        with mock.patch.object(plate_candidate, 'read_located_plate') as ocr:
            result = plate_candidate.analyze(image, self.reader)
        ocr.assert_not_called()
        self.assertEqual(result['method'], 'blue_priority')
        self.assertEqual(result['model_candidates']['black']['candidate'], '琼N574J4')
        self.assertEqual(result['plate'], '琼N374J4')

    def test_unaccepted_blue_read_keeps_its_first_candidate(self):
        image = self.read(RUNS / '20261127_131331/raw/015_plate_3_0.jpg')
        def unaccepted_reader(glyphs):
            return torch.zeros((len(glyphs), len(plate_candidate.CHARACTERS) + 1))

        with mock.patch.object(plate_candidate, 'blue_model', return_value=unaccepted_reader), \
                mock.patch.object(plate_candidate, 'reader_color', return_value='ambiguous'), \
                mock.patch.object(plate_candidate, 'read_located_plate') as ocr:
            result = plate_candidate.analyze(image, self.reader)
        ocr.assert_not_called()
        self.assertTrue(result['model_candidates']['black']['accepted'])
        self.assertFalse(result['model_candidates']['blue']['accepted'])
        self.assertIsNotNone(result['bbox'])
        self.assertIsNone(result['plate'])
        self.assertTrue(result['candidate'])

    def test_partial_candidates_vote_by_frequency_and_keep_first_on_tie(self):
        worker = self.worker()
        worker.staged_images = {}
        frame = np.zeros((80, 160, 3), dtype=np.uint8)

        def replay(readings):
            rows = [{'plate': None, 'candidate': value, 'bbox': [5, 5, 100, 40],
                     'scores': [.1] * 7, 'reason': '字符置信度偏低', 'method': 'seven_glyphs'}
                    for value in readings]
            with mock.patch.object(plate_candidate, 'analyze', side_effect=rows):
                return worker._plate('plate_1', [('raw/%d.jpg' % i, frame) for i in range(len(rows))], 'plate_1_test')

        majority = replay(['鲁Q38', '鲁Q38', '鲁Q3', None, None])
        self.assertEqual(majority['data']['plate_number'], '鲁Q38')
        self.assertEqual(majority['data']['read_status'], 'partial')
        self.assertEqual(majority['data']['vote_count'], 2)
        self.assertIn('车牌候选为鲁Q38', majority['sentence'])

        tied = replay(['沪A12', '苏B34', None, None, None])
        self.assertEqual(tied['data']['plate_number'], '沪A12')
        self.assertEqual(tied['data']['vote_count'], 1)

    def test_single_low_confidence_complete_candidate_is_output(self):
        worker = self.worker()
        worker.staged_images = {}
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        rows = [
            {'plate': None, 'candidate': '京A12345', 'bbox': [5, 5, 100, 40],
             'scores': [.1] * 7, 'reason': '字符置信度偏低', 'method': 'seven_glyphs'},
            {'plate': None, 'candidate': None, 'bbox': None, 'reason': '未找到牌面'},
            {'plate': None, 'candidate': None, 'bbox': None, 'reason': '未找到牌面'},
        ]
        with mock.patch.object(plate_candidate, 'analyze', side_effect=rows):
            result = worker._plate('plate_1', [('raw/%d.jpg' % i, frame) for i in range(len(rows))], 'plate_1_low')
        self.assertEqual(result['data']['plate_number'], '京A12345')
        self.assertEqual(result['data']['read_status'], 'complete')
        self.assertFalse(result['data']['confidence_passed'])
        self.assertIn('车牌候选为京A12345', result['sentence'])
        self.assertEqual(worker._broadcast_lines('plate_1', result), ['1号停车场车牌候选为京A12345'])

    def test_clear_black_keeps_original_reader(self):
        image = self.read(RUNS / '20261127_182500/raw/013_plate_2_0.jpg')
        with mock.patch.object(plate_candidate, 'reader_color', return_value='black'), \
                mock.patch.object(plate_candidate, 'blue_model') as blue:
            result = plate_candidate.analyze(image, self.reader)
        blue.assert_not_called()
        self.assertEqual(result['plate'], '甘U2492K')
        self.assertEqual(set(result['model_candidates']), {'black'})

    def test_blue_priority_complete_read_counts_from_one_mission_frame(self):
        worker = self.worker()
        path = RUNS / '20261127_182500/raw/013_plate_2_0.jpg'
        result = worker._recognize({'tag': 'plate_2', 'id': '013_plate_2'}, [(path.name, self.read(path))])
        self.assertEqual(result['data']['frames'][0]['method'], 'blue_priority')
        self.assertEqual(result['data']['frames'][0]['final_plate'], '甘U2492K')
        self.assertEqual(result['data']['plate_number'], '甘U2492K')
        self.assertEqual(worker._broadcast_lines('plate_2', result), ['2号停车场车牌号为甘U2492K'])

    def test_user_zip_plate_outputs_match_visual_references(self):
        archive = os.environ.get('PLATE_REPLAY_ZIP')
        if not archive:
            self.skipTest('set PLATE_REPLAY_ZIP to replay the supplied ZIP')
        baseline = json.loads(ZIP_BASELINE.read_text(encoding='utf-8'))
        with ZipFile(archive) as images:
            for item in baseline['items']:
                original = cv2.imdecode(np.frombuffer(images.read(item['name']), np.uint8), cv2.IMREAD_COLOR)
                resized = cv2.resize(original, (640, 480), interpolation=cv2.INTER_AREA)
                for field, frame in (('result', original), ('result_640x480', resized)):
                    with self.subTest(image=item['label'], size=field):
                        result = plate_candidate.analyze(frame, self.reader)
                        self.assertEqual(result['plate'], item['visual_reference'])
                        self.assertEqual(result['bbox'], item[field]['bbox'])
                        if item[field]['plate'] != item['visual_reference']:
                            self.assertEqual(result['method'], 'blue_priority')
                            self.assertIn('blue', result['model_candidates'])

    def test_yesterdays_non_plate_views_have_no_box(self):
        for run in REPLAY:
            raw = RUNS / run / 'raw'
            paths = sorted(raw.glob('*_meter_*.jpg')) + sorted(raw.glob('*_sign_*.jpg'))
            paths += sorted(raw.glob('traffic_light_*_decision.jpg'))
            self.assertEqual(len(paths), 12)
            for path in paths:
                with self.subTest(run=run, frame=path.name):
                    result = plate_candidate.analyze(self.read(path), self.reader)
                    self.assertIsNone(result['bbox'])
                    self.assertIsNone(result['plate'])
                    self.assertIsNone(result.get('method'))


if __name__ == '__main__':
    unittest.main()

# -*- coding: utf-8 -*-
"""Offline end-to-end test of the mission task worker disk protocol."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCRIPTS = ROOT / 'src/competition/scripts'
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / 'vision_training'))
import mission_io
from task_worker import ROUTE_TAGS, TaskWorker
import vision_overlay


class TaskWorkerProtocolTest(unittest.TestCase):
    def test_all_route_tags_produce_results_and_summary(self):
        source = next((ROOT / 'src/competition/datasets').rglob('*.png'), None)
        if source is None:
            source = next((ROOT / 'src/competition/datasets').rglob('*.jpg'), None)
        self.assertIsNotNone(source, 'src/competition/datasets 中没有可用图片')
        source_image = cv2.imread(str(source))
        self.assertIsNotNone(source_image)

        temporary = tempfile.mkdtemp(prefix='task_worker_test_')
        self.addCleanup(shutil.rmtree, temporary, ignore_errors=True)
        store = mission_io.RunStore.create(temporary, 'offline_task_worker_test.yaml')
        started = time.monotonic()
        process = subprocess.Popen(
            [sys.executable, '-B', str(SCRIPTS / 'task_worker.py'), store.directory, '--mute'],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        try:
            ready = Path(store.directory) / 'worker_ready'
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline and not ready.exists():
                if process.poll() is not None:
                    break
                time.sleep(.1)
            self.assertTrue(ready.exists(), 'worker 未完成模型预加载：%s' % self._output(process))

            raw = Path(store.directory) / 'raw'
            image_paths = []
            for index in range(3):
                target = raw / ('fixture_%02d.png' % index)
                shutil.copyfile(str(source), str(target))
                image_paths.append(str(target.relative_to(store.directory)))
            for index, tag in enumerate(ROUTE_TAGS, 1):
                job_id = '%03d_%s' % (index, tag)
                mission_io.atomic_json(store.path('jobs', job_id + '.json'), {
                    'id': job_id, 'tag': tag, 'images': image_paths,
                    'captured_at': time.time(), 'pose': [0.0, 0.0, 0.0],
                    'blocking': tag == 'building_D',
                })
            mission_io.atomic_json(store.path('jobs', 'END'), {'at': time.time(), 'skipped': []})
            try:
                output, _ = process.communicate(timeout=240)
            except subprocess.TimeoutExpired:
                process.kill()
                output, _ = process.communicate()
                self.fail('worker 未在240秒内完成：\n' + output)
            self.assertEqual(process.returncode, 0, output)

            summary_path = Path(store.directory) / 'summary.txt'
            self.assertTrue(summary_path.is_file(), output)
            summary_text = summary_path.read_text(encoding='utf-8')
            summary_json = mission_io.read_json(str(Path(store.directory) / 'summary.json'))
            results = mission_io.read_json(store.results_path)['jobs']
            self.assertEqual(set(results), {('%03d_%s' % (i, tag))
                                             for i, tag in enumerate(ROUTE_TAGS, 1)})
            self.assertEqual(summary_json['processed_jobs'], len(ROUTE_TAGS))
            self.assertIn('用时：识别 18 项，失败', summary_text)
            self.assertEqual(len(summary_text.splitlines()), len(set(summary_text.splitlines())))
            self.assertNotIn('\n未识别\n', summary_text)
            for job_id, result in results.items():
                self.assertIn(result['status'], ('ok', 'failed'), job_id)
                self.assertGreaterEqual(result['elapsed_s'], 0)
                self.assertEqual(len(result.get('annotated', [])), 1, job_id)
                result_image = Path(store.directory) / result['annotated'][0]
                self.assertTrue(result_image.is_file(), job_id)
                self.assertTrue(result_image.name.endswith('_result.jpg'), job_id)
                image = cv2.imread(str(result_image))
                self.assertIsNotNone(image, job_id)
                self.assertGreaterEqual(image.shape[0], source_image.shape[0] + 58, job_id)
                self.assertEqual(image.shape[1], source_image.shape[1], job_id)
                if result['status'] == 'failed':
                    self.assertTrue(result.get('error'), job_id)
            self.assertFalse(list(Path(store.directory, 'annotated').glob('*.tmp.jpg')))
            self.assertTrue(list(Path(store.directory, 'annotated_frames').glob('*.jpg')))
            result_images = list(Path(store.directory, 'annotated').glob('*_result.jpg'))
            self.assertEqual(len(result_images), len(ROUTE_TAGS))
            for tag in ('traffic_light_1', 'traffic_light_2'):
                result = results['%03d_%s' % (ROUTE_TAGS.index(tag) + 1, tag)]
                self.assertEqual(result['status'], 'failed')
                self.assertIn('mission_lights.wait_green', result['error'])

            event_rows = [json.loads(line) for line in
                          Path(store.directory, 'events.jsonl').read_text(encoding='utf-8').splitlines()]
            done = {row['job_id'] for row in event_rows if row.get('event') == 'job_done'}
            self.assertEqual(done, set(results))

            print('SUMMARY.TXT BEGIN')
            print(summary_text, end='')
            print('SUMMARY.TXT END')
            print('ELAPSED_SECONDS')
            for job_id in sorted(results):
                print('%s %.3f %s' % (job_id, results[job_id]['elapsed_s'], results[job_id]['status']))
            print('WORKER_TOTAL_SECONDS %.3f' % (time.monotonic() - started))
            print('RUN_DIR %s' % store.directory)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()

    @staticmethod
    def _output(process):
        if process.poll() is None:
            return 'process still running'
        output, _ = process.communicate()
        return output


class SingleBucketConsensusTest(unittest.TestCase):
    def test_one_bucket_is_reported_when_two_frames_agree(self):
        temporary = tempfile.mkdtemp(prefix='task_worker_single_bucket_')
        self.addCleanup(shutil.rmtree, temporary, ignore_errors=True)
        store = mission_io.RunStore.create(temporary, 'single_bucket_test.yaml')
        worker = TaskWorker(store.directory, mute=True)
        self.addCleanup(worker.speaker.close)
        reader = (None, {'waste_categories': {'纸杯': 'kitchen_bin'}}, None, None)
        worker.models['trash_sorting'] = (object(), {'sorting_reader': reader}, Path('/unused/model'))

        bucket = {'bin_type': 'kitchen_bin', 'lid_state': 'open',
                  'waste_name': '纸杯', 'disposal_correctness': 'correct',
                  'bbox': [10, 20, 100, 160], 'patterns': [{'bbox': [30, 80, 70, 120]}]}
        inference = {'task': 'trash_sorting', 'bins': [bucket],
                     'detections': [{'label': 'kitchen_bin', 'lid_state': 'open',
                                     'bbox': [10, 20, 100, 160]}]}
        frame = np.zeros((200, 200, 3), dtype='uint8')
        frames = [('raw/one.jpg', frame), ('raw/two.jpg', frame), ('raw/three.jpg', frame)]
        with mock.patch('predict.infer', return_value=inference), \
                mock.patch('predict.annotate', side_effect=lambda image, result: image.copy()), \
                mock.patch('trash_sorting.pooled_reading', return_value=('纸杯', .9, {'frames': 3})):
            result = worker._trash(frames, 'single_trash')

        self.assertEqual(len(result['data']['bins']), 1)
        self.assertEqual(result['data']['bins'][0]['bin_type'], 'kitchen_bin')
        self.assertEqual(result['data']['bins'][0]['waste_name'], '纸杯')
        self.assertEqual(len(result['data']['frame_results']), 3)      # 11-26 每帧都读，按桶合并
        self.assertIn('厨余垃圾桶状态为打开', result['sentence'])
        worker.completed['single_trash'] = dict(result, id='single_trash', tag='trash')
        with mock.patch('builtins.print'):
            worker._write_summary()
        summary = Path(store.directory, 'summary.txt').read_text(encoding='utf-8')
        self.assertIn(result['sentence'], summary)
        self.assertNotIn('垃圾垃圾桶', summary)


class ParkingAggregationTest(unittest.TestCase):
    def setUp(self):
        self.worker = TaskWorker.__new__(TaskWorker)
        self.worker.completed = {}

    def test_second_point_does_not_fall_back_to_its_local_count(self):
        result = {'status': 'ok', 'tag': 'bike_area_2',
                  'sentence': '停车区内非机动车正常1辆，倒伏0辆',
                  'data': {'normal': 1, 'fallen': 0, 'uncertain': 0}}
        self.worker._parking_total_sentence(result)
        self.assertEqual(result['sentence'], '停车区内非机动车：未识别（停车区非机动车第1部分未识别）')
        self.assertEqual(result['data']['part_sentence'], '停车区内非机动车正常1辆，倒伏0辆')

    def test_second_point_sentence_uses_unique_scene_count(self):
        self.worker.completed['first'] = {
            'status': 'ok', 'tag': 'bike_area_1', 'sentence': '停车区第1部分非机动车正常2辆，倒伏1辆',
            'data': {'normal': 2, 'fallen': 1, 'uncertain': 0}}
        result = {'status': 'ok', 'tag': 'bike_area_2',
                  'sentence': '停车区内非机动车正常1辆，倒伏0辆',
                  'data': {'normal': 1, 'fallen': 0, 'uncertain': 0}}
        scene = {'status': 'confirmed', 'normal': 2, 'fallen': 1, 'uncertain': 0,
                 'duplicates_removed': 1}
        with mock.patch.object(self.worker, '_parking_scene', return_value=scene) as merge:
            self.worker._parking_total_sentence(result)
        merge.assert_called_once()
        self.assertEqual(result['sentence'], '停车区内非机动车正常2辆，倒伏1辆')
        self.assertEqual(result['data']['parking_scene']['duplicates_removed'], 1)

    def test_two_counts_without_identity_evidence_are_not_added(self):
        self.worker.completed['first'] = {
            'status': 'ok', 'tag': 'bike_area_1', 'data': {'normal': 1, 'fallen': 0}}
        result = {'status': 'ok', 'tag': 'bike_area_2',
                  'sentence': '停车区内非机动车正常1辆，倒伏0辆',
                  'data': {'normal': 1, 'fallen': 0}}
        self.worker._parking_total_sentence(result)
        self.assertIn('双视角去重待确认', result['sentence'])
        self.assertNotIn('正常2辆', result['sentence'])
        self.assertFalse(self.worker._task_recognized('bike_area_2', result))

    def test_legacy_single_point_keeps_its_count(self):
        result = {'status': 'ok', 'tag': 'bike_area', 'data': {'normal': 2, 'fallen': 1}}
        self.assertEqual(self.worker._parking_total({'bike_area': result}),
                         '停车区内非机动车正常2辆，倒伏1辆')

    def test_saved_scene_is_reused_for_final_summary(self):
        temporary = tempfile.mkdtemp(prefix='parking_scene_summary_')
        self.addCleanup(shutil.rmtree, temporary, ignore_errors=True)
        store = mission_io.RunStore.create(temporary, 'offline_two_parking_views')
        worker = TaskWorker(store.directory, mute=True)
        frame = np.random.RandomState(26).randint(0, 255, (480, 640, 3)).astype(np.uint8)
        obj = {'label': 'normal', 'confidence': .9, 'bbox': [200, 230, 280, 420]}
        for index in (1, 2):
            relative = 'raw/view%d.png' % index
            cv2.imwrite(str(Path(store.directory) / relative), frame)
            data = {'normal': 1, 'fallen': 0, 'uncertain': 0, 'representative_frame': 0,
                    'source_images': [relative], 'frames': [{'detections': [obj]}]}
            result = {'id': 'bike%d' % index, 'tag': 'bike_area_%d' % index, 'status': 'ok',
                      'sentence': '停车区内非机动车正常1辆，倒伏0辆', 'data': data}
            if index == 2:
                worker._parking_total_sentence(result)
            worker.completed[result['id']] = result
        with mock.patch('parking_scene.fuse', side_effect=AssertionError('should reuse fusion')):
            with mock.patch('builtins.print'):
                worker._write_summary()
        summary = json.loads((Path(store.directory) / 'summary.json').read_text())
        self.assertEqual(summary['parking_scene']['normal'], 1)
        self.assertEqual(summary['parking_scene']['duplicates_removed'], 1)
        self.assertIn('停车区内非机动车正常1辆，倒伏0辆', summary['sentences'])


class ResultPresentationTest(unittest.TestCase):
    def test_people_result_boxes_keep_class_colors(self):
        worker = TaskWorker.__new__(TaskWorker)
        result = worker._result_boxes('street_A_1', {'frames': [{
            'detections': [
                {'label': 'community', 'bbox': [1, 2, 11, 12]},
                {'label': 'non_community', 'bbox': [20, 2, 30, 12]},
                {'label': 'back', 'bbox': [40, 2, 50, 12]},
            ]}], 'street_vehicle': {'frames': []}}, 0)
        colors = {label: color for _, label, color in result}
        self.assertEqual(colors['社区人员'], (0, 190, 0))
        self.assertEqual(colors['非社区人员'], (0, 0, 230))
        self.assertEqual(colors['背面人偶（不计数）'], (200, 140, 0))

    def test_long_chinese_conclusion_and_reason_are_not_clipped(self):
        worker = TaskWorker.__new__(TaskWorker)
        title = ('A街区第2点：社区5人，非社区0人；A街区有1辆非机动车违停，'
                 '结果已经多帧确认')
        subtitle = worker._result_subtitle('street_A_2')
        lines = worker._wrap_result_text(title, 624, 24)
        self.assertGreater(len(lines), 1)
        self.assertEqual(''.join(lines), title)
        font = vision_overlay._font(24)
        if font:
            self.assertTrue(all(font.getsize(line)[0] <= 624 for line in lines))
        frame = np.zeros((480, 640, 3), dtype='uint8')
        output, header = worker._result_banner(frame, title, subtitle)
        self.assertGreater(header, 58)
        self.assertEqual(output.shape, (480 + header, 640, 3))
        self.assertTrue(np.array_equal(output[header:], frame))
        failed = worker._result_title('trash', {'status': 'ok', 'sentence': '未识别',
                                               'data': {'frame_results': [{'bins': []}]}})
        self.assertIn('未识别（未检测到垃圾桶）', failed)
        self.assertEqual(worker._box_label({'label': 'back'}), '背面人偶（不计数）')

    def test_street_result_uses_frame_with_both_people_and_vehicle(self):
        worker = TaskWorker.__new__(TaskWorker)
        people = {'status': 'ok', 'sentence': None, 'data': {
            'people_recognized': True, 'community_count': 5, 'non_community_count': 0,
            'representative_frame': 0,
            'frames': [{'community': 5, 'non_community': 0},
                       {'community': 5, 'non_community': 0}]}}
        vehicles = {'sentence': 'A街区有1辆非机动车违停', 'data': {
            'vehicle_count': 1, 'frames': [{'count': 0}, {'count': 1}, {'count': 1}]}}
        with mock.patch.object(worker, '_people', return_value=people), \
                mock.patch.object(worker, '_street_vehicle', return_value=vehicles):
            result = worker._recognize({'tag': 'street_A_2', 'id': '003_street_A_2'}, [])
        self.assertEqual(result['data']['representative_frame'], 1)
        self.assertIn('社区5人，非社区0人', result['sentence'])
        self.assertIn('有1辆非机动车违停', result['sentence'])

    def test_building_rejects_names_the_reader_rejected(self):
        worker = TaskWorker.__new__(TaskWorker)
        worker.models = {'building_fire': (object(), {}, Path('/unused/model'))}
        worker.staged_images = {}
        raw = {'candidate': '锦华大厦', 'name': None}
        readings = [dict(raw, crop_checks=[{'candidate': name, 'score': .67}])
                    for name in ('嘉和大厦', '金辉大厦', '嘉和大厦')]
        inferences = [{'name_reading': reading, 'fire_count': 2} for reading in readings]
        image = np.zeros((200, 200, 3), dtype='uint8')
        frames = [('raw/%d.jpg' % i, image) for i in range(3)]
        with mock.patch('predict.infer', side_effect=inferences), \
                mock.patch('predict.annotate', side_effect=lambda frame, result: frame.copy()):
            result = worker._building('building_A', frames, 'building_regression')
        # 11-23 现场诊断后改规则：识别器自己拒识（name=None）的裁剪候选不能凑成楼名
        # （现场B楼"嘉禾"三帧被拒识，旧规则融合出错误的"金茂大厦"）
        self.assertEqual(result['sentence'], '未识别')
        self.assertEqual(len(result['data']['frame_results']), 3)

    def test_building_accepts_names_the_reader_accepted(self):
        worker = TaskWorker.__new__(TaskWorker)
        worker.models = {'building_fire': (object(), {}, Path('/unused/model'))}
        worker.staged_images = {}
        readings = [{'candidate': '嘉和大厦', 'name': '嘉和大厦', 'score': .9,
                     'crop_checks': [{'candidate': '嘉和大厦', 'score': .9}]} for _ in range(3)]
        inferences = [{'name_reading': reading, 'fire_count': 2} for reading in readings]
        image = np.zeros((200, 200, 3), dtype='uint8')
        frames = [('raw/%d.jpg' % i, image) for i in range(3)]
        with mock.patch('predict.infer', side_effect=inferences), \
                mock.patch('predict.annotate', side_effect=lambda frame, result: frame.copy()):
            result = worker._building('building_A', frames, 'building_accept')
        self.assertEqual(result['sentence'], '嘉和大厦发现火灾隐患2个')

    def test_random_building_outputs_first_candidate_without_two_votes(self):
        worker = TaskWorker.__new__(TaskWorker)
        worker.models = {'building_fire': (object(), {'output_first_name_candidate': True}, Path('/unused'))}
        worker.staged_images = {}
        readings = [{'candidate': name, 'name': None, 'score': score}
                    for name, score in (('山水大厦', .2), ('小学大厦', .1), ('春风大厦', .3))]
        inferences = [{'name_reading': row, 'fire_count': 2} for row in readings]
        frames = [('raw/%d.jpg' % i, np.zeros((200, 200, 3), np.uint8)) for i in range(3)]
        with mock.patch('predict.infer', side_effect=inferences), \
                mock.patch('predict.annotate', side_effect=lambda frame, result: frame.copy()):
            result = worker._building('building_A', frames, 'random_first')
        self.assertEqual(result['sentence'], '春风大厦发现火灾隐患2个')
        self.assertEqual(result['data']['vote_rule'], 'first_candidate')

    def test_random_building_prefers_majority_even_below_old_confidence(self):
        worker = TaskWorker.__new__(TaskWorker)
        worker.models = {'building_fire': (object(), {'output_first_name_candidate': True}, Path('/unused'))}
        worker.staged_images = {}
        readings = [{'candidate': name, 'name': None, 'score': score}
                    for name, score in (('山水大厦', .2), ('小学大厦', .9), ('山水大厦', .3))]
        frames = [('raw/%d.jpg' % i, np.zeros((200, 200, 3), np.uint8)) for i in range(3)]
        with mock.patch('predict.infer', side_effect=[{'name_reading': row, 'fire_count': 2} for row in readings]), \
                mock.patch('predict.annotate', side_effect=lambda frame, result: frame.copy()):
            result = worker._building('building_A', frames, 'random_majority')
        self.assertEqual(result['sentence'], '山水大厦发现火灾隐患2个')
        self.assertEqual(result['data']['name_votes'], 2)


class PeopleVehicleConfusionTest(unittest.TestCase):
    def setUp(self):
        self.person = {'label': 'non_community', 'confidence': .502,
                       'bbox': [447.31, 241.52, 515.92, 381.72]}
        self.vehicle = {'label': 'normal', 'confidence': .924,
                        'bbox': [439.82, 242.95, 527.66, 390.78]}

    def test_saved_scooter_box_is_rejected_as_a_person(self):
        self.assertTrue(TaskWorker._person_matches_vehicle(self.person, self.vehicle))

    def test_scooter_detector_missing_handlebar_margin_still_matches(self):
        vehicle = dict(self.vehicle, confidence=.868, bbox=[440.69, 256.41, 527.39, 386.06])
        self.assertTrue(TaskWorker._person_matches_vehicle(self.person, vehicle))

    def test_person_above_an_occluding_vehicle_is_retained(self):
        person = dict(self.person, bbox=[447., 200., 516., 381.])
        self.assertFalse(TaskWorker._person_matches_vehicle(person, self.vehicle))

    def test_only_low_score_non_community_and_strong_vehicle_are_filtered(self):
        for person in (dict(self.person, confidence=.8), dict(self.person, label='community'),
                       dict(self.person, label='back')):
            self.assertFalse(TaskWorker._person_matches_vehicle(person, self.vehicle))
        self.assertFalse(TaskWorker._person_matches_vehicle(
            self.person, dict(self.vehicle, confidence=.70)))

    def test_missing_vehicle_model_keeps_people(self):
        worker = TaskWorker.__new__(TaskWorker)
        worker.models = {}
        kept, audit = worker._people_vehicle_check([self.person], np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(kept, [self.person])
        self.assertEqual(audit['status'], 'vehicle_model_unavailable')

    def test_vehicle_check_failure_keeps_people(self):
        worker = TaskWorker.__new__(TaskWorker)
        worker.models = {'bike_state': (object(), {'confidence': .60}, Path('/unused/bike'))}
        with mock.patch('predict.infer', side_effect=RuntimeError('inference unavailable')):
            kept, audit = worker._people_vehicle_check(
                [self.person], np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(kept, [self.person])
        self.assertEqual(audit['status'], 'vehicle_check_failed')

    def test_unambiguous_people_do_not_run_another_detector(self):
        worker = TaskWorker.__new__(TaskWorker)
        worker.models = {'bike_state': (object(), {'confidence': .60}, Path('/unused/bike'))}
        people = [dict(self.person, confidence=.8), dict(self.person, label='community')]
        with mock.patch('predict.infer') as inference:
            kept, audit = worker._people_vehicle_check(
                people, np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(kept, people)
        self.assertEqual(audit['status'], 'not_needed')
        inference.assert_not_called()

    def test_full_frame_vehicle_check_does_not_change_counting_model_settings(self):
        worker = TaskWorker.__new__(TaskWorker)
        metadata = {'task': 'bike_state', 'confidence': .60}
        worker.models = {'bike_state': (object(), metadata, Path('/unused/bike'))}
        occluded = dict(self.person, bbox=[10., 200., 70., 380.])
        with mock.patch('predict.infer', return_value={'detections': [self.vehicle]}) as inference:
            kept, audit = worker._people_vehicle_check(
                [self.person, occluded], np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(kept, [occluded])
        self.assertEqual(audit['excluded'][0]['person'], self.person)
        self.assertEqual(metadata['confidence'], .60)
        self.assertEqual(inference.call_args[0][1]['confidence'], .85)


if __name__ == '__main__':
    unittest.main(verbosity=2)

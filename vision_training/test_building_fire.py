#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import building_name
import predict


class BuildingFireChecks(unittest.TestCase):
    @staticmethod
    def frame_result(name=None, count=1, bbox=(10, 10, 60, 32)):
        return dict(task='building_fire', status='recognized' if name else 'name_unavailable',
                    building_name=name, fire_count=count, nameplate_bbox=bbox,
                    name_reading=dict(name=name, candidate=name, score=.99, margin=.85))

    def test_name_crop_is_fixed_size_and_clamps_to_image_edges(self):
        frame = np.zeros((48, 64, 3), np.uint8)
        crop = building_name.crop_nameplate(frame, [-4, 2, 30, 40])
        self.assertEqual(crop.shape, (building_name.HEIGHT, building_name.WIDTH))

    def test_reader_rejects_weak_top_candidate(self):
        class FakeReader:
            def __call__(self, tensor):
                return torch.tensor([[2.0] + [0.0] * 23])

        with patch.object(building_name, 'patches_tensor',
                          return_value=torch.zeros((1, 1, building_name.HEIGHT, building_name.WIDTH))):
            result = building_name.read_name(
                FakeReader(),
                dict(names=building_name.NAMES, minimum_score=.99, minimum_margin=.5),
                np.zeros((48, 64, 3), np.uint8), [0, 2, 30, 40])
        self.assertIsNone(result['name'])
        self.assertEqual(result['candidate'], building_name.NAMES[0])

    def test_fire_count_is_kept_when_name_is_uncertain(self):
        objects = [dict(label='fire_icon', confidence=.9, bbox=[10, 10, 20, 20])]
        metadata = dict(task='building_fire', labels=['nameplate', 'fire_icon'], image_size=640,
                        confidence=.25, name_reader=(None, None), name_model_directory='reader',
                        building_thresholds=dict(nameplate=.60, fire_icon=.60))
        with patch.object(predict.core, 'detect', return_value=objects):
            result = predict.infer(None, metadata, np.zeros((48, 64, 3), np.uint8))
        self.assertEqual(result['status'], 'name_unavailable')
        self.assertEqual(result['fire_count'], 1)
        self.assertIsNone(result['building_name'])

    def test_temporal_consensus_hides_transient_names_and_holds_last_stable_name(self):
        consensus = predict.BuildingNameConsensus()

        outputs = [consensus.update(self.frame_result(name)) for name in
                   ('金茂大厦', '天悦大厦', '金茂大厦', '金茂大厦')]
        self.assertIsNone(outputs[0]['building_name'])
        self.assertIsNone(outputs[1]['building_name'])
        self.assertIsNone(outputs[2]['building_name'])
        self.assertEqual(outputs[3]['building_name'], '金茂大厦')
        for _ in range(4):
            held = consensus.update(self.frame_result(count=0, bbox=None))
            self.assertEqual(held['building_name'], '金茂大厦')
            self.assertEqual(held['stable_fire_count'], 1)
            self.assertTrue(held['temporal_holding'])
        cleared = consensus.update(self.frame_result(count=0, bbox=None))
        self.assertIsNone(cleared['building_name'])

    def test_rejected_top_candidates_do_not_vote_and_blank_frames_age_votes(self):
        consensus = predict.BuildingNameConsensus()
        weak = self.frame_result()
        weak['name_reading']['candidate'] = '天悦大厦'
        weak['name_reading']['crop_agreement'] = False
        for _ in range(5):
            self.assertIsNone(consensus.update(weak)['building_name'])
        good = self.frame_result('金茂大厦')
        for result in (good, good, weak, weak, weak, weak, good):
            self.assertIsNone(consensus.update(result)['building_name'])

    def test_new_fire_count_requires_votes_and_new_location_clears_old_result(self):
        consensus = predict.BuildingNameConsensus()
        for _ in range(3):
            original = consensus.update(self.frame_result('金茂大厦', count=1))
        self.assertEqual(original['stable_fire_count'], 1)
        for _ in range(2):
            newer = consensus.update(self.frame_result('金茂大厦', count=2))
            self.assertEqual(newer['stable_fire_count'], 1)
        self.assertEqual(consensus.update(self.frame_result('金茂大厦', count=2))['stable_fire_count'], 2)
        other = self.frame_result('天悦大厦', count=3, bbox=(140, 10, 190, 32))
        self.assertIsNone(consensus.update(other)['building_name'])
        self.assertIsNone(consensus.update(other)['building_name'])
        self.assertEqual(consensus.update(other)['building_name'], '天悦大厦')
        consensus.reset()
        self.assertIsNone(consensus.update(other)['building_name'])

    def test_false_plate_is_filtered_before_reading_without_losing_fire_boxes(self):
        objects = [dict(label='nameplate', confidence=.99, bbox=[0, 0, 45, 20]),
                   dict(label='fire_icon', confidence=.95, bbox=[8, 22, 18, 36])]
        metadata = dict(task='building_fire', labels=['nameplate', 'fire_icon'], image_size=640,
                        name_reader=(None, None), name_model_directory='reader',
                        building_thresholds=dict(nameplate=.60, fire_icon=.60),
                        nameplate_minimum_paper_fraction=.6)
        frame = np.zeros((48, 64, 3), np.uint8)
        frame[:, :, 0] = 180
        with patch.object(predict.core, 'detect', return_value=objects), \
                patch.object(building_name, 'read_name') as reader:
            result = predict.infer(None, metadata, frame)
            reader.assert_not_called()
        self.assertIsNone(result['building_name'])
        self.assertEqual(result['detections'], [objects[1]])
        self.assertEqual(result['fire_count'], 1)

    def _two_plate_metadata(self):
        return dict(task='building_fire', labels=['nameplate', 'fire_icon'], image_size=640,
                    name_reader=(None, None), name_model_directory='reader',
                    building_thresholds=dict(nameplate=.35, fire_icon=.60))

    def test_two_nameplates_use_the_only_confident_one(self):
        # 11-24 夜：画面里另有白纸被当成名牌；只有一个读出确定楼名就采用它
        objects = [dict(label='nameplate', confidence=.9, bbox=[100, 60, 240, 110]),
                   dict(label='nameplate', confidence=.8, bbox=[400, 200, 520, 250])]
        frame = np.full((480, 640, 3), 200, np.uint8)
        names = iter([dict(name='宏泰大厦', candidate='宏泰大厦', score=.99, margin=.9),
                      dict(name=None, candidate='锦华大厦', score=.4, margin=.1)])
        with patch.object(predict.core, 'detect', return_value=objects), \
                patch.object(building_name, 'read_name', side_effect=lambda *a: next(names)):
            result = predict.infer(None, self._two_plate_metadata(), frame)
        self.assertEqual(result['building_name'], '宏泰大厦')
        self.assertEqual(result['nameplate_bbox'], [100, 60, 240, 110])

    def test_two_confident_nameplates_stay_unrecognized(self):
        objects = [dict(label='nameplate', confidence=.9, bbox=[100, 60, 240, 110]),
                   dict(label='nameplate', confidence=.8, bbox=[400, 200, 520, 250])]
        frame = np.full((480, 640, 3), 200, np.uint8)
        names = iter([dict(name='宏泰大厦', candidate='宏泰大厦', score=.99, margin=.9),
                      dict(name='锦华大厦', candidate='锦华大厦', score=.99, margin=.9)])
        with patch.object(predict.core, 'detect', return_value=objects), \
                patch.object(building_name, 'read_name', side_effect=lambda *a: next(names)):
            result = predict.infer(None, self._two_plate_metadata(), frame)
        self.assertIsNone(result['building_name'])

    def test_camera_saves_confirming_frame_when_current_frame_disagrees(self):
        from test_predict import FakeLatestCamera, keys_after
        frames = [np.full((48, 64, 3), value, np.uint8) for value in range(6)]
        readings = [self.frame_result('金茂大厦')] * 3 + [self.frame_result(), self.frame_result()]
        infer = Mock(side_effect=readings)
        with patch('mission_camera.LatestCamera', return_value=FakeLatestCamera(frames[:5])), \
                patch.object(predict.cv2, 'namedWindow'), patch.object(predict.cv2, 'imshow'), \
                patch.object(predict.cv2, 'destroyAllWindows'), \
                patch.object(predict.cv2, 'waitKey', side_effect=keys_after(
                    lambda: infer.call_count, [(4, ord('s')), (5, ord('q'))])), \
                patch.object(predict, 'new_output', return_value=Path('/tmp/building')), \
                patch.object(predict, 'infer', infer), \
                patch.object(predict, 'annotate', side_effect=lambda frame, result: frame), \
                patch.object(predict, 'save') as saved:
            predict.camera_mode(None, dict(task='building_fire', temporal_consensus={}), Path('/model'), '0')
        saved.assert_called_once()
        saved_frame, saved_result = saved.call_args[0][2:]
        np.testing.assert_array_equal(saved_frame, frames[2])
        self.assertEqual(saved_result['building_name'], '金茂大厦')

    def test_partial_duplicate_does_not_merge_neighboring_stickers(self):
        objects = [dict(label='fire_icon', confidence=score, bbox=box) for score, box in
                   [(.95, [340, 290, 362, 317]), (.85, [336, 290, 351, 314]),
                    (.90, [309, 290, 331, 317])]]
        kept = predict.filter_building_objects(objects, dict(fire_icon=.60))
        self.assertEqual(kept, [objects[0], objects[2]])


if __name__ == '__main__':
    unittest.main()

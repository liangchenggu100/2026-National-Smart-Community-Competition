#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
import numpy as np
import torch

import predict


class FakeLatestCamera:
    """线程版预览的假相机：识别线程依次拿到 frames（None 表示断帧），显示线程拿到最近一帧。"""
    def __init__(self, frames):
        import threading
        self.frames, self.index, self.last, self.closed = list(frames), 0, None, False
        self.lock = threading.Lock()

    def after(self, timestamp, timeout=0.5, sequence=0):
        import threading, time
        with self.lock:
            if threading.current_thread().name == 'recognize':
                if self.index >= len(self.frames):
                    time.sleep(0.02)
                    raise RuntimeError('no frame')
                frame = self.frames[self.index]
                self.index += 1
                if frame is None:
                    raise RuntimeError('dropped')
                self.last = frame
                return frame, {'sequence': self.index}
            if self.last is None:
                raise RuntimeError('no frame')
            return self.last, {'sequence': self.index}

    def close(self):
        self.closed = True


def keys_after(calls, script):
    """waitKey 替身：script 里每项 (需要 infer 已调用的次数, 按键)，条件满足才返回该键。"""
    import time
    steps = list(script)
    def wait(_delay):
        time.sleep(0.01)
        if steps and calls() >= steps[0][0]:
            return steps.pop(0)[1]
        return -1
    return wait


class PreviewChecks(unittest.TestCase):
    def test_single_class_head_preserves_boxes_and_has_no_coco_class_gate(self):
        head = SimpleNamespace(nc=1, na=3, no=6,
                               m=torch.nn.ModuleList([torch.nn.Conv2d(8, 18, 1)]))
        layer = head.m[0]
        weight = layer.weight.detach().clone().view(3, 6, -1)
        bias = layer.bias.detach().clone().view(3, 6)
        predict.core.configure_single_class(head)
        self.assertTrue(torch.equal(layer.weight.view(3, 6, -1)[:, :5], weight[:, :5]))
        self.assertTrue(torch.equal(layer.bias.view(3, 6)[:, :5], bias[:, :5]))
        logits = layer(torch.randn(2, 8, 4, 4)).view(2, 3, 6, 4, 4)
        self.assertTrue(torch.all(logits[:, :, 5].sigmoid() > .999))
        multi = SimpleNamespace(nc=2, na=3, no=7,
                                m=torch.nn.ModuleList([torch.nn.Conv2d(8, 21, 1)]))
        before = {key: value.clone() for key, value in multi.m.state_dict().items()}
        predict.core.configure_single_class(multi)
        self.assertTrue(all(torch.equal(before[key], value) for key, value in multi.m.state_dict().items()))

    def test_counts_come_from_detections_even_if_positions_change(self):
        objects = [dict(label='fallen', confidence=.9, bbox=[1, 2, 40, 60]),
                   dict(label='normal', confidence=.9, bbox=[200, 20, 300, 200])]
        with patch.object(predict.core, 'detect', return_value=objects):
            result = predict.infer(None, dict(task='bike_state', labels=['normal', 'fallen'], image_size=416), np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(result['status_counts'], dict(normal=1, fallen=1, uncertain=0))
        self.assertEqual(predict.annotate(np.zeros((480, 640, 3), np.uint8), result).shape, (480, 640, 3))

    def test_bike_presence_only_reports_non_motor_vehicle_count(self):
        objects = [dict(label='non_motor_vehicle', confidence=.91, bbox=[20, 30, 120, 180]),
                   dict(label='non_motor_vehicle', confidence=.84, bbox=[200, 45, 320, 210])]
        with patch.object(predict.core, 'detect', return_value=objects):
            result = predict.infer(None, dict(task='bike_presence', labels=['non_motor_vehicle'], image_size=640),
                                   np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(result['vehicle_count'], 2)
        self.assertEqual(result['vehicle_semantics'], 'presence_only_no_upright_or_fallen_state')
        self.assertEqual(predict.summary(result), '检测到非机动车2辆')
        self.assertEqual(predict.annotate(np.zeros((480, 640, 3), np.uint8), result).shape, (480, 640, 3))

    def test_street_region_nms_drops_background_and_part_box_but_keeps_two_bikes(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        objects = [dict(label='non_motor_vehicle', confidence=.95, bbox=[10, 200, 120, 330]),
                   dict(label='non_motor_vehicle', confidence=.9, bbox=[20, 380, 280, 480]),
                   dict(label='non_motor_vehicle', confidence=.7, bbox=[100, 390, 270, 470]),
                   dict(label='non_motor_vehicle', confidence=.8, bbox=[330, 370, 600, 475])]
        result = predict.street_counting_objects(objects, frame,
                                                dict(minimum_bottom_fraction=.75, nms_iou=.25))
        self.assertEqual(result, [objects[1], objects[3]])
        self.assertEqual(predict.street_counting_objects(objects, frame, None), objects)

    def test_saved_side_view_duplicate_cannot_count_two_states_for_one_vehicle(self):
        objects = [dict(label='normal', confidence=.89, bbox=[114.8, 313.44, 176.95, 386.02]),
                   dict(label='fallen', confidence=.71, bbox=[96.69, 296.25, 199.43, 403.3]),
                   dict(label='normal', confidence=.76, bbox=[210.91, 294.65, 307.91, 404.68])]
        result = predict.consolidate_bike_states(objects)
        self.assertEqual(len(result), 2)
        self.assertEqual(set(r['label'] for r in result), {'normal', 'uncertain'})
        conflict = next(r for r in result if r['label'] == 'uncertain')
        self.assertTrue(conflict['state_conflict'])
        self.assertEqual(len(conflict['source_candidates']), 2)

    def test_close_fallen_vehicles_not_merged_by_containment(self):
        objects = [dict(label='fallen', confidence=.9, bbox=[100, 100, 200, 220]),
                   dict(label='fallen', confidence=.8, bbox=[115, 120, 180, 200]),
                   dict(label='normal', confidence=.9, bbox=[225, 100, 275, 220])]
        result = predict.consolidate_bike_states(objects)
        self.assertEqual(len(result), 3)
        self.assertEqual(sum(r['label'] == 'fallen' for r in result), 2)
        self.assertFalse(any('source_candidates' in r for r in result))

    def test_three_close_conflicting_candidates_cannot_chain_merge(self):
        objects = [dict(label='normal', confidence=.9, bbox=[100, 100, 200, 220]),
                   dict(label='fallen', confidence=.8, bbox=[115, 120, 180, 200]),
                   dict(label='fallen', confidence=.7, bbox=[114, 120, 179, 200])]
        result = predict.consolidate_bike_states(objects)
        self.assertEqual(len(result), 2)
        self.assertEqual({r['label'] for r in result}, {'uncertain', 'fallen'})

    def test_separate_normal_and_fallen_remain_separate(self):
        objects = [dict(label='fallen', confidence=.9, bbox=[10, 210, 160, 280]),
                   dict(label='normal', confidence=.9, bbox=[200, 100, 280, 280])]
        self.assertEqual(len(predict.consolidate_bike_states(objects)), 2)

    def test_lid_states_and_stickers_follow_individual_detections(self):
        objects = [dict(label='hazardous_bin_open', confidence=.9, bbox=[10, 100, 100, 280]),
                   dict(label='other_bin_closed', confidence=.8, bbox=[200, 100, 300, 280]),
                   dict(label='pattern_01', confidence=.7, bbox=[220, 200, 250, 240])]
        with patch.object(predict.core, 'detect', return_value=objects):
            result = predict.infer(None, dict(task='trash_lids', labels=[], image_size=640), np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(result['lid_state_counts'], dict(open=1, closed=1))
        self.assertEqual(result['bins'][0]['bin_type'], 'hazardous_bin')
        self.assertEqual(result['bins'][0]['lid_state'], 'open')
        self.assertEqual(result['bins'][1]['patterns'][0]['label'], 'pattern_01')
        self.assertIsNone(result['bins'][1]['waste_name'])
        self.assertIsNone(result['bins'][1]['disposal_correctness'])
        self.assertEqual(predict.annotate(np.zeros((480, 640, 3), np.uint8), result).shape, (480, 640, 3))
        self.assertIn('有害垃圾桶：开', predict.summary(result))

    def test_lids_never_fills_in_missing_bins_or_forces_all_open(self):
        with patch.object(predict.core, 'detect', return_value=[]):
            result = predict.infer(None, dict(task='trash_lids', labels=[], image_size=640), np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(result['bins'], [])
        self.assertEqual(result['lid_state_counts'], dict(open=0, closed=0))

    def test_trash_sorting_keeps_only_one_box_per_real_bin_type(self):
        bins = [
            dict(label='recyclable_bin', bin_type='recyclable_bin', confidence=.92,
                 bbox=[0, 290, 140, 468], patterns=[]),
            dict(label='kitchen_bin', bin_type='kitchen_bin', confidence=.93,
                 bbox=[131, 270, 271, 458], patterns=[]),
            dict(label='hazardous_bin', bin_type='hazardous_bin', confidence=.91,
                 bbox=[292, 275, 428, 452], patterns=[]),
            dict(label='other_bin', bin_type='other_bin', confidence=.95,
                 bbox=[434, 259, 583, 438], patterns=[{'label': 'waste_sticker'}]),
            dict(label='other_bin', bin_type='other_bin', confidence=.50,
                 bbox=[265, 231, 328, 315], patterns=[]),
        ]
        detections = [
            dict(label=item['label'], confidence=item['confidence'], bbox=item['bbox'])
            for item in bins
        ]
        detections.extend([
            dict(label='waste_sticker', confidence=.8, bbox=[20, 420, 60, 460]),
            dict(label='waste_sticker', confidence=.8, bbox=[180, 410, 225, 452]),
            dict(label='waste_sticker', confidence=.8, bbox=[342, 405, 387, 447]),
            dict(label='waste_sticker', confidence=.8, bbox=[505, 395, 552, 442]),
        ])

        selected_detections, selected_bins = predict.restrict_trash_bins(detections, bins)

        self.assertEqual(len(selected_bins), 4)
        self.assertEqual({item['bin_type'] for item in selected_bins},
                         set(predict.TRASH_BIN_TYPES))
        self.assertNotIn([265, 231, 328, 315], [item['bbox'] for item in selected_bins])
        self.assertEqual(sum(item['label'] in predict.TRASH_BIN_TYPES
                             for item in selected_detections), 4)
        self.assertEqual(sum(item['label'] == 'waste_sticker'
                             for item in selected_detections), 4)

    def test_trash_sorting_does_not_invent_missing_bin_types(self):
        bucket = dict(label='kitchen_bin', bin_type='kitchen_bin', confidence=.9,
                      bbox=[10, 100, 100, 280], patterns=[])
        detections = [dict(label='kitchen_bin', confidence=.9, bbox=bucket['bbox'])]
        selected_detections, selected_bins = predict.restrict_trash_bins(detections, [bucket])
        self.assertEqual(selected_bins, [bucket])
        self.assertEqual(selected_detections, detections)

    def test_edge_bin_recovery_requires_side_crop_and_alignment_with_bin_row(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        objects = [
            dict(label='bin', confidence=.85, bbox=[284, 242, 383, 388]),
            dict(label='bin', confidence=.83, bbox=[373, 269, 464, 379]),
            dict(label='bin', confidence=.80, bbox=[457, 255, 550, 378]),
            # A high-confidence background box above the bin row must not affect its geometry.
            dict(label='bin', confidence=.62, bbox=[212, 29, 293, 161]),
            dict(label='bin', confidence=.39, bbox=[564, 282, 640, 378]),
            dict(label='bin', confidence=.39, bbox=[540, 282, 615, 378]),
            dict(label='bin', confidence=.39, bbox=[564, 100, 640, 200]),
        ]
        self.assertEqual(predict.edge_trash_bin_candidates(objects, frame.shape), {4})

    def test_edge_bin_recovery_accepts_only_plausible_low_score_boundary_bin(self):
        import trash_sorting
        frame = np.zeros((480, 640, 3), np.uint8)
        objects = [
            dict(label='bin', confidence=.85, bbox=[284, 242, 383, 388]),
            dict(label='bin', confidence=.83, bbox=[373, 269, 464, 379]),
            dict(label='bin', confidence=.80, bbox=[457, 255, 550, 378]),
            dict(label='bin', confidence=.39, bbox=[564, 282, 640, 378]),
            dict(label='bin', confidence=.39, bbox=[540, 282, 615, 378]),
        ]
        metadata = dict(sorting_reader=object(), sorting_thresholds={'bin': .45, 'waste_sticker': .45})

        def read(_reader, _frame, bbox, attribute):
            if attribute == 'lid_state_observed':
                return 'open', None
            return ('other_bin' if bbox[0] < 350 else
                    'kitchen_bin' if bbox[0] < 420 else
                    'recyclable_bin' if bbox[0] < 555 else 'hazardous_bin'), None

        with patch.object(trash_sorting, 'reading', side_effect=read):
            detections, bins = predict.read_trash_sorting(objects, metadata, frame)
        self.assertEqual({item['bin_type'] for item in bins}, set(predict.TRASH_BIN_TYPES))
        self.assertIn([564, 282, 640, 378], [item['bbox'] for item in detections])
        self.assertNotIn([540, 282, 615, 378], [item['bbox'] for item in detections])

    def test_trash_sorting_detector_floor_is_low_only_for_edge_recovery(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        metadata = dict(task='trash_sorting', labels=['bin', 'waste_sticker'], image_size=416,
                        confidence=.45, sorting_reader=object(),
                        sorting_thresholds={'bin': .45, 'waste_sticker': .45})
        with patch.object(predict.core, 'detect', return_value=[]) as detect:
            predict.infer(None, metadata, frame)
        self.assertEqual(detect.call_args[0][-1], .30)

    def test_dropped_frame_cannot_save_previous_frame(self):
        old = np.full((480, 640, 3), 10, np.uint8)
        fresh = np.full((480, 640, 3), 230, np.uint8)
        camera = FakeLatestCamera([old, None, fresh])
        result = dict(task='bike_state', detections=[], status_counts=dict(normal=0, fallen=0))
        infer = Mock(return_value=result)
        with tempfile.TemporaryDirectory() as temp:
            with patch('mission_camera.LatestCamera', return_value=camera), \
                 patch.object(predict.cv2, 'waitKey', side_effect=keys_after(
                     lambda: infer.call_count, [(2, ord('s')), (2, ord('q'))])), \
                 patch.object(predict.cv2, 'namedWindow'), patch.object(predict.cv2, 'imshow'), \
                 patch.object(predict.cv2, 'destroyAllWindows'), \
                 patch.object(predict, 'new_output', return_value=Path(temp)), \
                 patch.object(predict, 'infer', infer), patch.object(predict, 'save') as saved:
                predict.camera_mode(None, dict(task='bike_state'), Path('/model'), '/dev/video0')
            self.assertEqual(saved.call_count, 1)
            self.assertTrue(np.array_equal(saved.call_args[0][2], fresh))
            self.assertTrue(camera.closed)



class NestedStickerTest(unittest.TestCase):
    def test_nested_sticker_boxes_keep_the_small_one(self):
        # 11-27 18:25 其他桶：大框连图标一起、小框只框白卡贴纸 → 只留小框，桶能读图案
        objects = [{'label': 'other_bin', 'bbox': [416, 252, 516, 377], 'confidence': .9},
                   {'label': 'waste_sticker', 'bbox': [444.8, 326.7, 500.7, 377.7], 'confidence': .72},
                   {'label': 'waste_sticker', 'bbox': [465.9, 340.0, 500.9, 376.8], 'confidence': .61}]
        bins = predict.associate_trash(objects, sticker_label='waste_sticker')
        self.assertEqual([p['bbox'] for p in bins[0]['patterns']], [[465.9, 340.0, 500.9, 376.8]])

    def test_separate_stickers_are_both_kept(self):
        objects = [{'label': 'other_bin', 'bbox': [0, 0, 200, 200], 'confidence': .9},
                   {'label': 'waste_sticker', 'bbox': [10, 100, 60, 150], 'confidence': .8},
                   {'label': 'waste_sticker', 'bbox': [120, 100, 170, 150], 'confidence': .8}]
        self.assertEqual(len(predict.associate_trash(objects, sticker_label='waste_sticker')[0]['patterns']), 2)

if __name__ == '__main__':
    unittest.main(verbosity=2)

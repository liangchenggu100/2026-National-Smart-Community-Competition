# -*- coding: utf-8 -*-
"""No camera/model required: geometry, identities and totals for two views."""
from pathlib import Path
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'vision_training'))
import parking_scene


def vehicle(box, label='normal'):
    return {'bbox': box, 'label': label, 'confidence': .9}


class ParkingSceneTest(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.image = np.random.RandomState(18).randint(0, 255, (480, 640, 3)).astype(np.uint8)
        self.objects = [vehicle([80, 240, 180, 420]), vehicle([290, 270, 440, 400], 'fallen'),
                        vehicle([500, 250, 600, 420])]

    def test_identical_vehicle_is_one_vehicle(self):
        a = self.objects[:1]
        result = parking_scene.fuse(self.image, a, self.image.copy(), a)
        self.assertEqual(result['status'], 'confirmed')
        self.assertEqual((result['normal'], result['fallen']), (1, 0))
        self.assertEqual(result['duplicates_removed'], 1)
        self.assertEqual(len(result['vehicles'][0]['observations']), 2)

    def test_one_common_and_two_unique_vehicles(self):
        result = parking_scene.fuse(self.image, self.objects[:2], self.image.copy(), self.objects[1:])
        self.assertEqual((result['normal'], result['fallen']), (2, 1))
        self.assertEqual(result['duplicates_removed'], 1)
        self.assertEqual(len({v['id'] for v in result['vehicles']}), 3)

    def test_same_model_at_distinct_positions_stays_two(self):
        result = parking_scene.fuse(self.image, self.objects[:1], self.image.copy(), self.objects[2:])
        self.assertEqual(result['normal'], 2)
        self.assertEqual(result['duplicates_removed'], 0)

    def test_conflicting_states_are_one_uncertain_vehicle(self):
        first = self.objects[:1]
        second = [dict(first[0], label='fallen')]
        result = parking_scene.fuse(self.image, first, self.image.copy(), second)
        self.assertEqual((result['normal'], result['fallen'], result['uncertain']), (0, 0, 1))

    def test_no_features_does_not_guess_sum(self):
        blank = np.zeros_like(self.image)
        result = parking_scene.fuse(blank, self.objects[:1], blank + 1, self.objects[:1])
        self.assertEqual(result['status'], 'unresolved')
        self.assertIsNone(result['normal'])

    def test_empty_view_needs_no_identity_guess(self):
        blank = np.zeros_like(self.image)
        result = parking_scene.fuse(blank, self.objects, blank + 1, [])
        self.assertEqual((result['normal'], result['fallen']), (2, 1))
        self.assertEqual(result['identity_basis'], 'one_empty_view')

    def test_ambiguous_neighbours_do_not_merge_greedily(self):
        box = self.objects[:1]
        duplicate = [box[0], dict(box[0], bbox=[85, 240, 185, 420])]
        result = parking_scene.fuse(self.image, box, self.image.copy(), duplicate)
        self.assertEqual(result['status'], 'unresolved')
        self.assertIsNone(result['normal'])

    def test_partial_second_detection_is_not_added_after_matching_first(self):
        first = self.objects[:1]
        second = [first[0], vehicle([110, 240, 180, 420])]
        result = parking_scene.fuse(self.image, first, self.image.copy(), second)
        self.assertEqual(result['status'], 'unresolved')
        self.assertIsNone(result['normal'])

    def test_vehicle_parallax_disagreement_is_not_assumed_distinct(self):
        first = self.objects[:1]
        links = [((90, 250), (90, 250)), ((160, 250), (160, 250)),
                 ((90, 400), (90, 400)), ((160, 400), (160, 400))]
        scene = {'status': 'confirmed', 'method': 'reciprocal_sift_ransac',
                 'matrix': [[1, 0, 180], [0, 1, 0], [0, 0, 1]]}
        with mock.patch('parking_scene.register', return_value=(scene, links)):
            result = parking_scene.fuse(self.image, first, self.image.copy(), first)
        self.assertEqual(result['status'], 'unresolved')
        self.assertIsNone(result['normal'])

    def test_translated_overlapping_images_register_and_merge(self):
        # A known image translation simulates overlap, not physical 3-D accuracy.
        matrix = np.float32([[1, 0, -120], [0, 1, -12]])
        second = cv2.warpAffine(self.image, matrix, (640, 480))
        a = [self.objects[1]]
        b = [vehicle([170, 258, 320, 388], 'fallen')]
        result = parking_scene.fuse(self.image, a, second, b)
        self.assertEqual(result['registration']['status'], 'confirmed')
        self.assertEqual((result['normal'], result['fallen']), (0, 1))
        self.assertEqual(result['duplicates_removed'], 1)

    def test_scene_uses_ids_in_one_review_canvas(self):
        result = parking_scene.fuse(self.image, self.objects[:1], self.image.copy(), self.objects[:1])
        preview = parking_scene.draw_scene(self.image, self.image.copy(), result)
        self.assertEqual(preview.shape[1], 960)
        self.assertGreater(preview.shape[0], 480)


if __name__ == '__main__':
    unittest.main(verbosity=2)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import unittest
import cv2
import numpy as np

from fit_reader import angular_error, valid_registration
from read_pointers import Reader, draw_result


class ReaderChecks(unittest.TestCase):
    def test_homography_rejects_reflection_and_degenerate_results(self):
        self.assertTrue(valid_registration(np.eye(3), (480, 640)))
        self.assertFalse(valid_registration(np.array([[-1., 0, 640], [0, 1, 0], [0, 0, 1]]), (480, 640)))
        self.assertFalse(valid_registration(np.zeros((3, 3)), (480, 640)))
        self.assertFalse(valid_registration(np.eye(3)*float('nan'), (480, 640)))
        self.assertEqual(angular_error(359, 1), 2)

    def test_blank_image_returns_unknown_instead_of_fixed_values(self):
        reader = Reader()
        image = np.full((480, 640, 3), 255, np.uint8)
        result = reader.read(image)
        self.assertEqual(result['status'], 'unrecognized')
        self.assertEqual(result['gauges'], {})
        self.assertFalse(result['both_needles_detected'])
        self.assertEqual(draw_result(image, result).shape, image.shape)

    def test_unreviewed_scale_exposes_only_approximate_candidate(self):
        reader = Reader()
        image = cv2.imread(reader.model['source_image'])
        result = reader.read(image)
        self.assertTrue(result['both_needles_detected'])
        self.assertFalse(result['numeric_scale_reviewed'])
        for gauge in result['gauges'].values():
            self.assertIsNone(gauge['value'])
            self.assertIsNotNone(gauge['approximate_value'])
            self.assertEqual(len(gauge['center_px']), 2)
            self.assertEqual(len(gauge['tip_px']), 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)

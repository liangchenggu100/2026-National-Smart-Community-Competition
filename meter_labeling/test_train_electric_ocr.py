# -*- coding: utf-8 -*-
"""Offline checks for digital meter digit training helpers."""
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from train_electric_ocr import (DIGITS, SEGMENTS, WINDOW_SIZE,
                               extract_digit_patch, synthetic_digit, create_hog,
                               feature, load_datasets, sha256)


class ElectricOcrTrainingTests(unittest.TestCase):
    def test_class_map_covers_all_digits(self):
        self.assertEqual(DIGITS, '0123456789')
        self.assertEqual(set(SEGMENTS), set(DIGITS))
        self.assertEqual(len(set(SEGMENTS.values())), 10)

    def test_extracts_four_fixed_character_cells(self):
        frame = np.full((100, 160, 3), 230, np.uint8)
        for i in range(4):
            cv2.putText(frame, str(i + 1), (i * 40 + 12, 66),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (10, 10, 10), 2)
        bbox = [0, 0, 160, 100]
        patches = [extract_digit_patch(frame, bbox, i) for i in range(4)]
        self.assertEqual([image.shape for image in patches],
                         [(WINDOW_SIZE[1], WINDOW_SIZE[0])] * 4)
        self.assertTrue(all(image.std() > 0 for image in patches))

    def test_synthetic_digits_produce_finite_hog_features(self):
        hog = create_hog()
        for value in DIGITS:
            image = synthetic_digit(value, np.random.RandomState(ord(value)))
            vector = feature(hog, image)
            self.assertEqual(vector.dtype, np.float32)
            self.assertTrue(np.isfinite(vector).all())
            self.assertGreater(float(vector.sum()), 0.0)

    def test_multiple_annotation_sessions_combine_and_duplicate_images_reject(self):
        with tempfile.TemporaryDirectory(prefix='electric_ocr_sets_') as temporary:
            root = Path(temporary)
            annotation_paths = []
            for session_index in range(2):
                source = root / ('session_%d' % session_index) / 'images'
                source.mkdir(parents=True)
                manifest, images = [], {}
                for image_index in range(4):
                    name = '%02d.png' % image_index
                    frame = np.full((48, 64, 3), 170 + session_index * 20 + image_index,
                                    np.uint8)
                    path = source / name
                    self.assertTrue(cv2.imwrite(str(path), frame))
                    manifest.append(dict(file=name, sha256=sha256(path), width=64, height=48))
                    images[name] = dict(reviewed=True, status='labeled',
                                        bbox_px=[0, 0, 64, 48], value='123.4')
                annotation = root / ('labels_%d.json' % session_index)
                annotation.write_text(json.dumps(dict(source=str(source), manifest=manifest,
                                                       images=images)), encoding='utf-8')
                annotation_paths.append(annotation)
            datasets, records = load_datasets(annotation_paths)
            self.assertEqual(len(datasets), 2)
            self.assertEqual(len(records), 8)
            with self.assertRaises(ValueError):
                load_datasets([annotation_paths[0], annotation_paths[0]])


if __name__ == '__main__':
    unittest.main(verbosity=2)

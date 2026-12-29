# -*- coding: utf-8 -*-
"""Checks conversion of reviewed OCR boxes into detector annotations."""
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from prepare_electric_screen_detection import convert, digest


class ElectricScreenDetectionPreparationTests(unittest.TestCase):
    def make_annotation(self, root, name, offset):
        source = root / name / 'images'
        source.mkdir(parents=True)
        manifest, images = [], {}
        for index in range(4):
            filename = '%02d.png' % index
            frame = np.full((64, 96, 3), 120, np.uint8)
            frame[0, 0, 0] = offset + index
            path = source / filename
            self.assertTrue(cv2.imwrite(str(path), frame))
            manifest.append(dict(file=filename, sha256=digest(path), width=96, height=64))
            images[filename] = dict(reviewed=True, status='labeled',
                                   bbox_px=[10, 12, 80, 48], value='123.4')
        annotation_path = root / (name + '.json')
        annotation_path.write_text(json.dumps(dict(source=str(source), manifest=manifest,
                                                   images=images)), encoding='utf-8')
        return annotation_path

    def test_converts_multiple_sessions_and_preserves_boxes(self):
        with tempfile.TemporaryDirectory(prefix='electric_screen_convert_') as temporary:
            root = Path(temporary)
            first = self.make_annotation(root, 'first', 1)
            second = self.make_annotation(root, 'second', 10)
            data = convert([first, second])
            self.assertEqual(data['task'], 'electric_screen')
            self.assertEqual(len(data['images']), 8)
            self.assertEqual(data['images'][0]['objects'],
                             [dict(label='screen', bbox=[10, 12, 80, 48])])

    def test_rejects_duplicate_source_images(self):
        with tempfile.TemporaryDirectory(prefix='electric_screen_duplicate_') as temporary:
            annotation = self.make_annotation(Path(temporary), 'first', 1)
            with self.assertRaisesRegex(ValueError, '重复原图'):
                convert([annotation, annotation])


if __name__ == '__main__':
    unittest.main(verbosity=2)

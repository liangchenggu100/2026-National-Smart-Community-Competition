# -*- coding: utf-8 -*-
"""贴纸训练协议回归；只用临时目录、合成图，无相机/网络/车辆。"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import trash_local as trash
import cv2
import numpy as np


class TrashTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='trash_test_')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.entries = []
        for index, split in enumerate(('train', 'train', 'val', 'test')):
            image = np.full((80, 160, 3), 150 + index * 5, np.uint8)
            cv2.circle(image, (35, 35), 15 + index, (20, 20, 20), -1)
            cv2.rectangle(image, (100, 17), (130, 55), (20, 20, 20), 4)
            path = self.root / ('image_%d.png' % index)
            cv2.imwrite(str(path), image)
            self.entries.append({'image': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                 'split': split, 'objects': [
                                     {'label': 'round', 'bbox': [10, 10, 65, 65]},
                                     {'label': 'square', 'bbox': [90, 10, 145, 65]}]})
        self.annotation = {'labels': {'round': {}, 'square': {}}, 'images': self.entries}
        self.path = self.root / 'annotations.json'

    def write(self):
        self.path.write_text(json.dumps(self.annotation))
        return trash.load_annotations(self.path)

    def test_source_hash_mismatch_prevents_training_on_changed_photos(self):
        self.entries[0]['sha256'] = 'wrong'
        with self.assertRaisesRegex(ValueError, '校验'):
            self.write()

    def test_duplicate_photo_across_splits_is_rejected(self):
        self.entries[3].update(image=self.entries[0]['image'], sha256=self.entries[0]['sha256'])
        with self.assertRaisesRegex(ValueError, '重复'):
            self.write()

    def test_out_of_bounds_crop_is_rejected(self):
        self.entries[0]['objects'][0]['bbox'] = [-1, 10, 65, 65]
        with self.assertRaisesRegex(ValueError, '超出'):
            self.write()

    def test_training_needs_all_categories_and_multiple_originals(self):
        self.entries[1]['objects'].pop()
        with self.assertRaisesRegex(ValueError, '每类至少'):
            self.write()

    def test_classifier_roundtrip_and_holdout_metrics(self):
        _, classes, images, samples = self.write()
        model = trash.StickerClassifier(classes)
        training = [sample for sample in samples if sample['split'] == 'train']
        model.fit([model.feature(s['crop']) for s in training],
                  [classes.index(s['label']) for s in training], 10)
        directory = self.root / 'model'
        directory.mkdir()
        model.svm.save(str(directory / 'svm.xml'))
        (directory / 'model.json').write_text(json.dumps({'format': trash.FORMAT, 'classes': classes}))
        restored, _ = trash.StickerClassifier.load(directory)
        result = trash.evaluate(restored, samples, 'test')
        self.assertEqual((result['source_images'], result['crop_count']), (1, 2))
        self.assertEqual(result['correct'], 2)
        self.assertEqual(result['images_all_annotated_crops_correct'], 1)
        self.assertIn('not detection', result['scope'])
        self.assertTrue(all(p['image'].endswith('image_3.png') for p in result['predictions']))
        trash.save_evidence(self.root / 'test', images, result)
        self.assertTrue((self.root / 'test' / 'predictions.jpg').exists())

if __name__ == '__main__':
    unittest.main()

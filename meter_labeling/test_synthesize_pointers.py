# -*- coding: utf-8 -*-
"""合成来源、几何标签、原图保护及刻度确认的离线回归。"""
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import synthesize_pointers as module
from label_pointers import digest


class SynthesisTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='meter_synthetic_test_')
        self.root = Path(self.tmp.name)
        self.source_dir = self.root / 'source'
        self.source_dir.mkdir()
        self.source = self.source_dir / 'dial.png'
        frame = np.full((140, 180, 3), 180, np.uint8)
        cv2.line(frame, (50, 50), (62, 25), (15, 15, 15), 4)
        cv2.line(frame, (95, 95), (80, 110), (15, 15, 15), 3)
        cv2.imwrite(str(self.source), frame)
        self.before = self.source.read_bytes()
        self.reference = dict(schema_version=1, source_image=str(self.source), source_sha256=digest(self.source),
                              scale_method='individual_manually_located_printed_ticks_no_angle_interpolation', gauges={})
        for name, center, low, high, count, start, radius in (
                ('temperature', [50, 50], -30, 50, 9, 140, 35),
                ('humidity', [95, 95], 0, 100, 6, 315, 25)):
            ticks = []
            for value, angle in zip(np.linspace(low, high, count), np.linspace(start, start + 240, count)):
                theta = math.radians(angle)
                ticks.append(dict(value=float(value), point_px=[center[0] + radius * math.cos(theta),
                                                               center[1] + radius * math.sin(theta)], reviewed=False))
            self.reference['gauges'][name] = dict(center_px=center,
                old_tip_px=[62, 25] if name == 'temperature' else [80, 110],
                old_tail_px=[46, 58] if name == 'temperature' else [100, 90],
                erase_width_px=22, body_width_px=4, tail_length_px=8, ticks=ticks)
        self.config = self.root / 'ticks.json'
        self.save_config()

    def tearDown(self):
        self.tmp.cleanup()

    def save_config(self):
        self.config.write_text(json.dumps(self.reference))

    def generate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return module.generate(self.config, self.root / 'generated')

    def test_full_grid_geometry_masks_and_source_preserved(self):
        batch = self.generate()
        data = json.loads((batch / 'labels.json').read_text())
        self.assertEqual(data['count'], 54)
        self.assertEqual(len(list((batch / 'images').glob('*.png'))), 54)
        self.assertEqual(len(list((batch / 'pointer_masks').glob('*.png'))), 54)
        values = set()
        for item in data['images']:
            self.assertEqual(digest(batch / item['image']), item['sha256'])
            image = cv2.imread(str(batch / item['image']))
            mask = cv2.imread(str(batch / item['pointer_mask']), 0)
            self.assertEqual(image.shape[:2], mask.shape)
            self.assertEqual(set(np.unique(mask)), {0, 1, 2})
            values.add(tuple(item['gauges'][k]['value'] for k in module.KEYS))
            for k in module.KEYS:
                g = item['gauges'][k]
                direction = np.asarray(g['scale_point_px']) - g['center_px']
                drawn = np.asarray(g['tip_px']) - g['center_px']
                self.assertAlmostEqual(float(np.cross(direction, drawn)), 0, places=8)
                self.assertGreater(float(direction @ drawn), 0)
        self.assertEqual(len(values), 54)
        self.assertEqual(self.before, self.source.read_bytes())

    def test_synthetic_never_claimed_independent_accuracy_or_training_ready(self):
        batch = self.generate()
        data = json.loads((batch / 'labels.json').read_text())
        self.assertTrue(data['synthetic'])
        self.assertFalse(data['ready_for_training'])
        self.assertFalse(data['independent_evaluation'])
        self.assertFalse(data['all_ticks_reviewed'])
        self.assertEqual(len({x['source_group'] for x in data['images']}), 1)
        self.assertTrue(all(x['source_group'] == data['source_group'] for x in data['images']))
        self.assertEqual(data['source_sha256'], digest(self.source))

    def test_erase_is_local_and_new_batches_do_not_overwrite(self):
        data, frame = module.load_reference(self.config)
        clean, mask = module.repair_background(frame, data)
        np.testing.assert_array_equal(clean[mask == 0], frame[mask == 0])
        first = self.generate()
        before = digest(first / 'images/00001.png')
        second = self.generate()
        self.assertNotEqual(first, second)
        self.assertEqual(before, digest(first / 'images/00001.png'))
        latest = json.loads((self.root / 'generated/latest.json').read_text())
        self.assertEqual(latest['batch'], str(second))

    def test_tampered_image_or_bad_ticks_rejected_before_output(self):
        cv2.imwrite(str(self.source), np.zeros((140, 180, 3), np.uint8))
        with self.assertRaises(ValueError):
            self.generate()
        self.source.write_bytes(self.before)
        for change in ('out_of_frame', 'duplicate', 'reversed', 'wrong_range'):
            data = copy.deepcopy(self.reference)
            ticks = data['gauges']['temperature']['ticks']
            if change == 'out_of_frame':
                ticks[0]['point_px'] = [-2, 30]
            elif change == 'duplicate':
                ticks[1]['value'] = ticks[0]['value']
            elif change == 'reversed':
                ticks[1]['point_px'] = ticks[-1]['point_px']
            else:
                ticks[0]['value'] = -29
            self.config.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                self.generate()
        self.assertFalse((self.root / 'generated').exists())

    def test_outputs_cannot_be_written_into_source_or_real_labels(self):
        for path in (self.source_dir, self.source_dir / 'derived', module.HERE / 'labels'):
            with self.assertRaises(ValueError):
                module.generate(self.config, path)
        self.assertEqual(self.before, self.source.read_bytes())

    def test_calibration_requires_review_and_preserves_original_and_seed(self):
        working = self.root / 'calibration/ticks.json'
        actions = [ord('s')] + [13] * 15 + [ord('s'), ord('q')]
        seed_before = self.config.read_bytes()
        with mock.patch.object(module, 'REFERENCE', self.config), \
                mock.patch.object(module, 'WORKING', working), \
                mock.patch.object(module, 'screen_dimensions', return_value=(800, 600)), \
                mock.patch.dict('os.environ', {'DISPLAY': ':unit-test'}), \
                mock.patch('cv2.namedWindow'), mock.patch('cv2.resizeWindow'), \
                mock.patch('cv2.moveWindow'), mock.patch('cv2.setMouseCallback'), \
                mock.patch('cv2.imshow'), mock.patch('cv2.destroyAllWindows'), \
                mock.patch('cv2.waitKey', side_effect=actions), \
                mock.patch.object(module, 'generate') as generate, \
                contextlib.redirect_stdout(io.StringIO()):
            module.calibrate(self.root / 'output')
        self.assertEqual(generate.call_count, 1)
        generate.assert_called_once_with(working, self.root / 'output')
        saved = json.loads(working.read_text())
        self.assertTrue(all(t['reviewed'] for g in saved['gauges'].values() for t in g['ticks']))
        self.assertEqual(seed_before, self.config.read_bytes())
        self.assertEqual(self.before, self.source.read_bytes())


if __name__ == '__main__':
    unittest.main()

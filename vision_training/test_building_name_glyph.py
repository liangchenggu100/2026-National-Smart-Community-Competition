# -*- coding: utf-8 -*-
"""Random field names, automatic localization and top-candidate output policy."""
import copy
import json
from pathlib import Path
import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import building_characters
import building_name_glyph
from predict import BuildingNameConsensus

ROOT = Path(__file__).resolve().parents[1]


class RandomBuildingNameTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader, cls.metadata = building_name_glyph.load_reader(
            ROOT / 'vision_training/models/building_name_glyph/20261129_random_prefix_v5')

    def test_random_field_names_localize_without_any_detector_box(self):
        for filename, expected in (('006_building_A_0.jpg', '诗雨大厦'),
                                   ('008_building_C_0.jpg', '望舒大厦')):
            with self.subTest(filename=filename):
                frame = cv2.imread(str(ROOT / 'src/competition/runs/20261127_182500/raw' / filename))
                result = building_name_glyph.read_scene(frame, self.reader, self.metadata)
                self.assertEqual(result['name'], expected)
                self.assertEqual(result['name'], result['candidate'])
                self.assertFalse(result['dictionary_name_matching'])
                self.assertTrue(result['first_candidate_output'])
                self.assertIsNotNone(result['nameplate_bbox'])

    def test_new_combinations_do_not_require_a_name_dictionary(self):
        font = ImageFont.truetype(str(building_characters.FONTS / 'NotoSansCJK-Regular.ttc'),
                                  36, index=building_characters.FONT_INDEX)
        for prefix in ('山水', '小学'):
            image = Image.new('RGB', (480, 300), (190, 190, 190))
            draw = ImageDraw.Draw(image)
            draw.rectangle((140, 60, 300, 115), fill='white')
            draw.text((145, 60), prefix + '大厦', font=font, fill='black')
            result = building_name_glyph.read_scene(np.asarray(image), self.reader, self.metadata)
            self.assertEqual(result['name'], prefix + '大厦')

    def test_blank_image_has_no_name_to_fabricate(self):
        frame = np.full((480, 640, 3), 200, np.uint8)
        result = building_name_glyph.read_scene(frame, self.reader, self.metadata)
        self.assertIsNone(result['candidate'])
        self.assertIsNone(result['name'])

    def test_preview_outputs_first_candidate_before_three_votes(self):
        consensus = BuildingNameConsensus(output_first_candidate=True)
        result = consensus.update(dict(status='recognized', building_name='山水大厦',
                                       nameplate_bbox=[10, 10, 110, 40], fire_count=2,
                                       name_reading={'name': '山水大厦', 'candidate': '山水大厦',
                                                     'score': .1, 'margin': .001}))
        self.assertEqual(result['building_name'], '山水大厦')
        self.assertTrue(result['temporal_first_candidate'])

    def test_qinghe_saved_field_image_is_read_without_truth_input(self):
        frame = cv2.imread(str(ROOT / 'vision_training/checks/building_fire/'
                               '20261128_201431_19zqol4l/source_dalou.png'))
        result = building_name_glyph.read_scene(frame, self.reader, self.metadata)
        self.assertEqual(result['name'], '青禾大厦')
        self.assertEqual(result['glyph_candidate'], '育禾大厦')
        self.assertEqual(len(result['ocr_refinement']['views']), 2)

    @staticmethod
    def _ambiguous_reading():
        row = json.loads((ROOT / 'vision_training/checks/building_fire/'
                          '20261128_201431_19zqol4l/0001.json').read_text())
        frame = cv2.imread(str(ROOT / 'vision_training/checks/building_fire/'
                               '20261128_201431_19zqol4l/source_dalou.png'))
        return frame, copy.deepcopy(row['name_reading'])

    def test_conflicting_ocr_views_preserve_first_glyph_candidate(self):
        frame, reading = self._ambiguous_reading()
        variants = [dict(text='青禾大厦', score=.99), dict(text='育禾大厦', score=.99)]
        with mock.patch('building_name_ocr.read_prepared_line', side_effect=variants):
            result = building_name_glyph.refine_prefix(frame, reading, self.reader, self.metadata)
        self.assertEqual(result['name'], '育禾大厦')
        self.assertEqual(result['ocr_refinement']['corrections'], [])

    def test_high_ocr_scores_require_support_from_observed_glyph(self):
        frame, reading = self._ambiguous_reading()
        with mock.patch('building_name_ocr.read_prepared_line', return_value=dict(text='水禾大厦', score=.99)):
            result = building_name_glyph.refine_prefix(frame, reading, self.reader, self.metadata)
        self.assertEqual(result['name'], '育禾大厦')

    def test_clear_glyph_ranks_do_not_use_ocr(self):
        frame, reading = self._ambiguous_reading()
        for char in reading['characters'][:2]:
            char['alternatives'][1]['similarity'] = char['alternatives'][0]['similarity'] - .15
        with mock.patch('building_name_ocr.read_prepared_line') as ocr:
            result = building_name_glyph.refine_prefix(frame, reading, self.reader, self.metadata)
        ocr.assert_not_called()
        self.assertEqual(result['name'], '育禾大厦')

    def test_ocr_failure_preserves_first_glyph_candidate(self):
        frame, reading = self._ambiguous_reading()
        with mock.patch('building_name_ocr.read_prepared_line',
                        return_value=dict(text='', score=0., error='ocr_timeout')):
            result = building_name_glyph.refine_prefix(frame, reading, self.reader, self.metadata)
        self.assertEqual(result['name'], '育禾大厦')
        self.assertTrue(result['first_candidate_output'])

    def test_wider_leading_crop_recovers_missing_radical(self):
        reader, metadata = building_name_glyph.load_reader(
            ROOT / 'vision_training/models/building_name_glyph/20261128_random_prefix_v4')
        frame = cv2.imread(str(ROOT / 'src/competition/datasets/04_楼宇火灾/C楼/'
                               '20261120_130210_lplg8h5y/images/00006_20261120_130351_296123.png'))
        result = building_name_glyph.read_scene(frame, reader, metadata)
        self.assertEqual(result['name'], '锦绣大厦')
        self.assertEqual(result['leading_crop_refinement']['chosen_character'], '锦')
        self.assertEqual(result['segmented_candidate'], '息绣大厦')

    def test_candidate_keeps_the_existing_character_inventory(self):
        old = json.loads((ROOT / 'vision_training/models/building_name_glyph/'
                          '20261128_random_prefix_v3/model.json').read_text())
        new = json.loads((ROOT / 'vision_training/models/building_name_glyph/'
                          '20261128_random_prefix_v4/model.json').read_text())
        self.assertEqual(new['character_model'], old['character_model'])
        self.assertEqual(len(self.reader['glyph_reader'][0]['characters']), 3899)

    def test_close_glyph_uses_rectified_ocr_and_narrow_existing_glyph_crops(self):
        frame = cv2.imread(str(ROOT / 'src/competition/datasets/04_楼宇火灾/A楼/'
                               '20261120_122916_0wm29_z9/images/00005_20261120_123311_965461.png'))
        result = building_name_glyph.read_scene(frame, self.reader, self.metadata)
        self.assertEqual(result['name'], '嘉禾大厦')
        evidence = result['ocr_refinement']['crop_consensus']
        self.assertGreaterEqual(evidence['votes'], 3)
        self.assertEqual(evidence['candidate'], '嘉')
        self.assertEqual(result['glyph_candidate'], '摹禾大厦')
        self.assertEqual(result['characters'][0]['source'], 'ocr_and_narrow_crop_consensus')


if __name__ == '__main__':
    unittest.main()

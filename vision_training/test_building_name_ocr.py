# -*- coding: utf-8 -*-
import subprocess
import unittest
from unittest import mock

import numpy as np

from building_name_ocr import consensus, located_prefix, normalized_name, parse_tsv, read_prepared_line


class ChineseBuildingNameTest(unittest.TestCase):
    def test_unseen_common_character_combination_is_allowed(self):
        self.assertEqual(normalized_name('山 水 大 厦'), '山水大厦')

    def test_suffix_is_never_filled_in(self):
        for text in ('山水', '山水大', '山水大夏', '山水大学', ''):
            self.assertIsNone(normalized_name(text))

    def test_only_two_observed_han_prefix_characters_are_allowed(self):
        for text in ('山水云大厦', 'A水大厦', '123大厦', '山水大厦。'):
            self.assertIsNone(normalized_name(text))

    def test_single_high_score_is_not_accepted(self):
        result = consensus([{'candidate': '山水大厦', 'score': .99}])
        self.assertIsNone(result['name'])

    def test_two_agreeing_variants_are_accepted(self):
        result = consensus([{'candidate': '山水大厦', 'score': .90},
                            {'candidate': '山水大厦', 'score': .92}])
        self.assertEqual(result['name'], '山水大厦')

    def test_conflicting_names_do_not_pick_the_highest_score(self):
        result = consensus([{'candidate': '山水大厦', 'score': .99},
                            {'candidate': '山木大厦', 'score': .90}])
        self.assertIsNone(result['name'])

    def test_invalid_reading_does_not_force_a_known_name(self):
        result = consensus([{'candidate': None, 'text': '和和平大厦', 'score': .99}])
        self.assertIsNone(result['name'])

    def test_character_tokens_are_joined_without_a_name_dictionary(self):
        text = 'level\tconf\ttext\n5\t90\t山\n5\t92\t水\n5\t95\t大厦\n'
        result = parse_tsv(text)
        self.assertEqual(result['candidate'], '山水大厦')
        self.assertGreater(result['score'], .90)

    def test_prefix_uses_suffix_shape_evidence_without_a_name_list(self):
        self.assertEqual(located_prefix('山水夫厦', suffix_observed=True), '山水')
        self.assertIsNone(located_prefix('山水夫厦', suffix_observed=False))
        self.assertEqual(located_prefix('山水大厦'), '山水')
        for text in ('山水', '山水云大厦', 'A水大厦', '山水大厦。'):
            self.assertIsNone(located_prefix(text, suffix_observed=True))

    def test_refinement_ocr_errors_return_evidence_instead_of_raising(self):
        for error, expected in ((FileNotFoundError('tesseract'), 'ocr_unavailable'),
                                (subprocess.TimeoutExpired('tesseract', .1), 'ocr_timeout')):
            with self.subTest(error=expected), mock.patch('building_name_ocr.subprocess.run', side_effect=error):
                result = read_prepared_line(np.full((48, 192), 255, np.uint8), .1)
                self.assertEqual(result['error'], expected)
                self.assertEqual(result['text'], '')


if __name__ == '__main__':
    unittest.main()

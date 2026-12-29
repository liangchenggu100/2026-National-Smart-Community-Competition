# -*- coding: utf-8 -*-
"""Real field duplicate and adjacent/occluded mannequin counting regressions."""
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import people_local


def person(box, score=.9, label='community'):
    return {'bbox': list(box), 'confidence': score, 'label': label}


class PeopleColumnsTest(unittest.TestCase):
    def test_field_head_should_not_add_a_fourth_community_person(self):
        detections = [
            person([39.38, 216.09, 116.17, 380.13], .93746),
            person([468.3, 217.71, 528.68, 371.56], .93020),
            person([253.12, 207.33, 324.48, 377.12], .91213),
            person([240.58, 187.87, 302.3, 258.66], .44542),
        ]
        before = json.dumps(detections, sort_keys=True)
        kept = people_local.one_per_image_column(detections)
        self.assertEqual(len(kept), 3)
        self.assertNotIn(detections[-1], kept)
        self.assertIn(detections[2], kept)
        self.assertEqual(json.dumps(detections, sort_keys=True), before)

    def test_same_height_adjacent_people_remain_separate(self):
        first = person([220, 205, 280, 375])
        second = person([240, 207, 300, 377], .8)
        self.assertEqual(len(people_local.one_per_image_column([first, second])), 2)

    def test_short_person_in_another_column_is_preserved(self):
        first = person([250, 207, 325, 377])
        second = person([185, 170, 245, 240], .7)
        self.assertEqual(len(people_local.one_per_image_column([first, second])), 2)

    def test_horizontal_overlap_without_vertical_overlap_is_not_partial_duplicate(self):
        first = person([250, 250, 325, 420])
        second = person([235, 150, 300, 220], .7)
        self.assertEqual(len(people_local.one_per_image_column([first, second])), 2)

    def test_original_same_column_rule_uses_highest_confidence_across_classes(self):
        first = person([250, 250, 310, 420], .7, 'community')
        second = person([251, 140, 311, 230], .9, 'non_community')
        self.assertEqual(people_local.one_per_image_column([first, second]), [second])

    def test_single_occluded_upper_body_is_retained(self):
        partial = person([240.58, 187.87, 302.3, 258.66], .44542)
        self.assertEqual(people_local.one_per_image_column([partial]), [partial])

    def test_shuffled_input_does_not_restore_duplicate(self):
        full = person([253.12, 207.33, 324.48, 377.12], .91213)
        partial = person([240.58, 187.87, 302.3, 258.66], .44542)
        self.assertEqual(people_local.one_per_image_column([partial, full]), [full])

    def test_empty_frame(self):
        self.assertEqual(people_local.one_per_image_column([]), [])


if __name__ == '__main__':
    unittest.main()

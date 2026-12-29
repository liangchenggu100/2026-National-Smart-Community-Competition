# -*- coding: utf-8 -*-
"""Offline checks for digital meter box/value annotation and source protection."""
import io
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from label_electric import ElectricLabels, original_point, run_ui, view_layout


class ElectricLabelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='meter_electric_labels_test_')
        self.root = Path(self.tmp.name)
        self.source = self.root/'session'/'images'
        self.source.mkdir(parents=True)
        self.original = self.source/'001.png'
        cv2.imwrite(str(self.original), np.full((160, 200, 3), 60, np.uint8))
        self.original_bytes = self.original.read_bytes()
        self.labels = ElectricLabels(self.source, self.root/'labels')

    def tearDown(self):
        self.tmp.cleanup()

    def test_box_and_reading_persist_separately_from_unchanged_source(self):
        self.labels.set_bbox(0, 160, 100, 20, 30)
        self.labels.confirm(0, '613.9')
        self.labels.save()
        loaded = ElectricLabels(self.source, self.root/'labels')
        item = loaded.entry(0)
        self.assertEqual(item['bbox_px'], [20, 30, 160, 100])
        self.assertEqual(item['value'], '613.9')
        self.assertEqual(loaded.stats(), dict(total=1, reviewed=1, labeled=1, unreadable=0))
        self.assertEqual(self.original_bytes, self.original.read_bytes())
        self.assertFalse((loaded.directory/'annotated'/'001.png.png').is_file())

    def test_unreadable_is_resolved_without_inventing_a_value(self):
        self.labels.unreadable(0)
        self.labels.save()
        self.assertEqual(self.labels.stats(), dict(total=1, reviewed=1, labeled=0, unreadable=1))
        self.assertIsNone(self.labels.entry(0)['value'])

    def test_invalid_box_and_value_are_rejected(self):
        for bbox in [(10, 10, 15, 15), (math.inf, 1, 20, 30)]:
            with self.assertRaises(ValueError):
                self.labels.set_bbox(0, *bbox)
        self.labels.set_bbox(0, 10, 10, 100, 100)
        for value in ('', '1A2', '.123', '12.', '1.2.3'):
            with self.assertRaises(ValueError):
                self.labels.confirm(0, value)

    def test_output_under_source_and_changed_source_are_rejected(self):
        with self.assertRaises(ValueError):
            ElectricLabels(self.source, self.source/'labels')
        self.labels.save()
        cv2.imwrite(str(self.original), np.zeros((160, 200, 3), np.uint8))
        with self.assertRaises(ValueError):
            ElectricLabels(self.source, self.root/'labels')
        with self.assertRaises(ValueError):
            self.labels.frame(0)

    def test_gui_drag_maps_back_to_original_box_and_saves_reading(self):
        callbacks = {}
        screen = (800, 600)
        layout = view_layout(200, 160, 1.1, screen)
        left, top, image_width, image_height = layout['image_rect']
        def view_x(value):
            return left + int(round(value * image_width / 200.))
        def view_y(value):
            return top + int(round(value * image_height / 160.))
        actions = [
            ('down', view_x(20), view_y(30), 255),
            ('move', view_x(160), view_y(100), 255),
            ('up', view_x(160), view_y(100), 255),
            ('key', None, None, ord('6')),
            ('key', None, None, ord('1')),
            ('key', None, None, ord('3')),
            ('key', None, None, 13),
            ('key', None, None, ord('q')),
        ]

        def wait_key(milliseconds):
            kind, x, y, key = actions.pop(0)
            if kind == 'down':
                callbacks['mouse'](cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
            elif kind == 'move':
                callbacks['mouse'](cv2.EVENT_MOUSEMOVE, x, y, 0, None)
            elif kind == 'up':
                callbacks['mouse'](cv2.EVENT_LBUTTONUP, x, y, 0, None)
            return key

        with mock.patch.dict('os.environ', {'DISPLAY': ':unit-test'}), \
                mock.patch('cv2.namedWindow'), mock.patch('cv2.destroyAllWindows'), \
                mock.patch('cv2.resizeWindow'), mock.patch('cv2.moveWindow'), \
                mock.patch('label_electric.screen_dimensions', return_value=screen), \
                mock.patch('cv2.setMouseCallback', side_effect=lambda name, fn: callbacks.update(mouse=fn)), \
                mock.patch('cv2.imshow'), mock.patch('cv2.waitKey', side_effect=wait_key), \
                mock.patch('sys.stdout', new_callable=io.StringIO):
            run_ui(self.labels, 1.1)

        loaded = ElectricLabels(self.source, self.root/'labels')
        self.assertEqual(loaded.entry(0)['bbox_px'], [20, 30, 160, 100])
        self.assertEqual(loaded.entry(0)['value'], '613')
        self.assertTrue(loaded.entry(0)['reviewed'])
        self.assertEqual(self.original_bytes, self.original.read_bytes())
        self.assertTrue((loaded.directory/'annotated'/'001.png.png').is_file())

    def test_layout_maps_only_image_area(self):
        layout = view_layout(640, 480, 1.1, (1024, 600))
        left, top, width, height = layout['image_rect']
        self.assertIsNone(original_point(layout, 1, 1))
        point = original_point(layout, left+width*.25, top+height*.75)
        self.assertAlmostEqual(point[0], 160)
        self.assertAlmostEqual(point[1], 360)
        self.assertLessEqual(layout['canvas_size'][1], 500)


if __name__ == '__main__':
    unittest.main(verbosity=2)

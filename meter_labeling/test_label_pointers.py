# -*- coding: utf-8 -*-
"""无相机/无窗口的标注存盘与错误标签保护检查。"""
import hashlib
import io
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from label_pointers import Labels, overlay, run_ui, view_layout, original_point, render_view


class LabelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='meter_labels_test_')
        self.root = Path(self.tmp.name)
        self.source = self.root/'session'/'images'
        self.source.mkdir(parents=True)
        self.original = self.source/'001.png'
        cv2.imwrite(str(self.original), np.full((160, 200, 3), 190, np.uint8))
        self.original_bytes = self.original.read_bytes()
        self.labels = Labels(self.source, self.root/'labels')

    def tearDown(self):
        self.tmp.cleanup()

    def pointer(self, key):
        self.labels.point(0, key, 50, 50)
        self.labels.point(0, key, 80, 20)

    def test_numeric_labels_resume_without_touching_images(self):
        for key, value in [('temperature', 19), ('humidity', 52)]:
            self.pointer(key)
            self.labels.confirm_value(0, key, value)
        self.labels.save()
        again = Labels(self.source, self.root/'labels')
        self.assertEqual(again.stats()['both_numeric'], 1)
        self.assertTrue(again.entry(0)['reviewed'])
        self.assertAlmostEqual(again.gauge(0, 'temperature')['angle_deg_image_clockwise'], 315)
        self.assertEqual(self.original_bytes, self.original.read_bytes())
        self.assertNotEqual(overlay(again.frame(0), again.entry(0)).tobytes(), again.frame(0).tobytes())

    def test_unknown_values_never_become_numeric_labels(self):
        self.pointer('temperature')
        self.labels.unknown(0, 'temperature')
        self.labels.unreadable(0, 'humidity')
        self.assertTrue(self.labels.entry(0)['reviewed'])
        self.assertEqual(self.labels.stats()['both_numeric'], 0)
        self.assertEqual(self.labels.stats()['numeric'], {'temperature': 0, 'humidity': 0})
        self.assertIsNone(self.labels.gauge(0, 'temperature')['value'])

    def test_out_of_range_nonfinite_or_incomplete_labels_rejected(self):
        with self.assertRaises(ValueError):
            self.labels.confirm_value(0, 'temperature', 22)
        for key, value in [('temperature', -31), ('temperature', 51),
                           ('humidity', -1), ('humidity', 101),
                           ('temperature', float('nan')), ('humidity', float('inf'))]:
            self.labels.undo(0, key, reset=True)
            self.pointer(key)
            with self.assertRaises(ValueError):
                self.labels.confirm_value(0, key, value)

    def test_undo_invalidates_prior_confirmation(self):
        self.pointer('temperature')
        self.labels.confirm_value(0, 'temperature', 18)
        self.labels.unreadable(0, 'humidity')
        self.assertTrue(self.labels.entry(0)['reviewed'])
        self.labels.undo(0, 'temperature')
        self.assertFalse(self.labels.entry(0)['reviewed'])
        self.assertIsNone(self.labels.gauge(0, 'temperature')['value'])
        self.assertIsNone(self.labels.gauge(0, 'temperature')['tip_px'])

    def test_changed_source_rejected_on_resume_and_during_work(self):
        self.labels.save()
        cv2.imwrite(str(self.original), np.zeros((160, 200, 3), np.uint8))
        with self.assertRaises(ValueError):
            Labels(self.source, self.root/'labels')
        with self.assertRaises(ValueError):
            self.labels.frame(0)

    def test_invalid_points_and_output_in_source_rejected(self):
        for x, y in [(-1, 20), (200, 20), (10, 160), (math.inf, 4)]:
            with self.assertRaises(ValueError):
                self.labels.point(0, 'humidity', x, y)
        self.labels.point(0, 'humidity', 30, 30)
        with self.assertRaises(ValueError):
            self.labels.point(0, 'humidity', 31, 31)
        with self.assertRaises(ValueError):
            Labels(self.source, self.source/'labels')

    def test_gui_events_save_original_coordinates_and_unknown_separately(self):
        callbacks = {}
        screen = (1024, 600)
        layout = view_layout(200, 160, 1.3, screen)
        actions = [((50, 50), 255), ((80, 20), ord('-')),
                   (None, ord('5')), (None, ord('.')), (None, ord('5')), (None, 13),
                   ((70, 100), 255), ((110, 130), ord('?')), (None, ord('n')), (None, ord('q'))]

        def wait_key(milliseconds):
            point, key = actions.pop(0)
            if point:
                left, top, width, height = layout['image_rect']
                callbacks['mouse'](cv2.EVENT_LBUTTONDOWN,
                                   left+int(point[0]*width/200),
                                   top+int(point[1]*height/160), 0, None)
            return key

        with mock.patch.dict('os.environ', {'DISPLAY': ':unit-test'}), \
                mock.patch('cv2.namedWindow'), mock.patch('cv2.destroyAllWindows'), \
                mock.patch('cv2.resizeWindow'), mock.patch('cv2.moveWindow'), \
                mock.patch('label_pointers.screen_dimensions', return_value=screen), \
                mock.patch('cv2.setMouseCallback', side_effect=lambda name, fn: callbacks.update(mouse=fn)), \
                mock.patch('cv2.imshow'), mock.patch('cv2.waitKey', side_effect=wait_key), \
                mock.patch('sys.stdout', new_callable=io.StringIO):
            run_ui(self.labels, 1.3)
        loaded = Labels(self.source, self.root/'labels')
        self.assertEqual(loaded.gauge(0, 'temperature')['value'], -5.5)
        self.assertEqual(loaded.gauge(0, 'temperature')['center_px'], [50., 50.])
        self.assertEqual(loaded.gauge(0, 'humidity')['tip_px'], [110., 130.])
        self.assertEqual(loaded.gauge(0, 'humidity')['status'], 'pointer_only')
        self.assertTrue(loaded.entry(0)['reviewed'])
        self.assertEqual(loaded.stats()['both_numeric'], 0)
        self.assertTrue((loaded.directory/'annotated'/'001.png.png').exists())
        self.assertEqual(self.original_bytes, self.original.read_bytes())

    def test_layout_fits_small_screens_and_maps_image_coordinates(self):
        for screen in ((1920, 1080), (1366, 768), (1024, 600), (800, 600), (640, 480)):
            for zoom in (.5, 1.1, 3.):
                layout = view_layout(640, 480, zoom, screen)
                width, height = layout['canvas_size']
                self.assertLessEqual(width, screen[0]-40)
                self.assertLessEqual(height, screen[1]-100)
                self.assertIsNone(original_point(layout, 10, 20))
                left, top, w, h = layout['image_rect']
                self.assertIsNone(original_point(layout, left+w, top+10))
                self.assertIsNone(original_point(layout, left, top+h))
                point = original_point(layout, left+w*.25, top+h*.75)
                self.assertAlmostEqual(point[0], 160)
                self.assertAlmostEqual(point[1], 360)

    def test_input_is_rendered_at_the_top_and_pending_text_survives_resume(self):
        self.pointer('temperature')
        self.labels.gauge(0, 'temperature')['pending_input'] = '22'
        self.labels.save()
        labels = Labels(self.source, self.root/'labels')
        with mock.patch('PIL.ImageDraw.ImageDraw.text', autospec=True) as text:
            frame, layout = render_view(labels.frame(0), labels.entry(0), 0, 1,
                                        'temperature', '输入后按回车', 1.1, (1024, 600))
        first = text.call_args_list[2]
        self.assertIn('输入：[22]', first[0][2])
        self.assertLess(first[0][1][1], layout['image_rect'][1])
        self.assertEqual(labels.gauge(0, 'temperature')['pending_input'], '22')
        self.assertLessEqual(frame.shape[0], 500)
        self.assertEqual(self.original_bytes, self.original.read_bytes())


if __name__ == '__main__':
    unittest.main()

# -*- coding: utf-8 -*-
"""Offline checks for independent frozen-candidate evaluation."""
import unittest

from evaluate_electric_ocr import ensure_disjoint


class ElectricOcrEvaluationTests(unittest.TestCase):
    def test_rejects_images_seen_during_training(self):
        training = [dict(sha256='same', path='/train/one.png')]
        evaluation = [dict(sha256='same', path='/test/copy.png')]
        with self.assertRaisesRegex(ValueError, '重复原图'):
            ensure_disjoint(training, evaluation)

    def test_accepts_unseen_images(self):
        training = [dict(sha256='train', path='/train/one.png')]
        evaluation = [dict(sha256='test', path='/test/one.png')]
        ensure_disjoint(training, evaluation)


if __name__ == '__main__':
    unittest.main(verbosity=2)

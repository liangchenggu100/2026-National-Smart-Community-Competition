# -*- coding: utf-8 -*-
"""Offline regressions for interpreting short chassis speed tests."""
from __future__ import division
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
import speed_test


def sample(t, command, measured):
    return [t, command, measured, None, measured, 0.]


class SpeedStatsTests(unittest.TestCase):
    def test_startup_and_overshoot_are_distinguished_from_steady_speed(self):
        rows = [sample(0., .25, 0.), sample(.25, .25, 0.),
                sample(.5, .25, .20), sample(.75, .25, .30),
                sample(1., .25, .25), sample(1.25, 0., .20)]
        stats = speed_test.held_speed_stats(rows, 2, .25)
        self.assertAlmostEqual(stats['mean_including_startup'], .15)
        self.assertAlmostEqual(stats['peak'], .30)
        self.assertAlmostEqual(stats['tail_0_5s_mean'], .25)
        self.assertFalse(stats['steady_state_confirmed'])

    def test_separate_holds_do_not_form_a_fake_long_cruise(self):
        rows = [sample(0., .25, .10), sample(.1, .25, .10),
                sample(.2, 0., 0.), sample(1., .25, .20), sample(2., .25, .22)]
        stats = speed_test.held_speed_stats(rows, 4, .25)
        self.assertEqual(stats['start_s'], 1.)
        self.assertEqual(stats['duration_s'], 1.)
        self.assertAlmostEqual(stats['mean_including_startup'], .21)

    def test_short_hold_has_no_half_second_tail(self):
        stats = speed_test.held_speed_stats([sample(.2, .25, .12)], 2, .25)
        self.assertIsNone(stats['tail_0_5s_mean'])

    def test_no_target_hold_is_reported_as_missing(self):
        self.assertIsNone(speed_test.held_speed_stats([sample(0., .05, 0.)], 2, .25))


if __name__ == '__main__':
    unittest.main()

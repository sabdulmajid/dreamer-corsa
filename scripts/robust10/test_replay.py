"""Protect the decision denominators and the matched replay conditions."""
from copy import deepcopy
import unittest

from scripts.robust10.check_replay import REPORT, aggregate, read, totals, validate_group


class ReplayTest(unittest.TestCase):
    def test_missed_and_extra_are_different_rates(self):
        group = totals([[8, 2, 1, 3, 1, 8, 1., 3.], [8, 0, 0, 0, 0, 8, 1., 5.]])
        self.assertEqual(group['missed_pct'], 50)
        self.assertAlmostEqual(group['false_pct'], 100*3/14, places=4)
        self.assertEqual(group['pedal_mae'], .5)
        with self.assertRaises(ValueError):
            validate_group([8, 2, 0, 1, 2, 8, 1., 3.], 8)

    def test_missing_arm_or_mispaired_window(self):
        rows = read(REPORT)['rows']
        for invalid in [rows[1:], rows + rows[:1]]:
            with self.assertRaises(ValueError):
                aggregate(invalid)
        copy = deepcopy(rows)
        copy[0]['windows'][0][5] = 3
        with self.assertRaises(ValueError):
            aggregate(copy)

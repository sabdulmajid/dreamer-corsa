"""Run the swap table and replay cross-checks without ML dependencies."""
import unittest

from scripts.memory9.swap import EVIDENCE, PATHS, audit, read, table_hash


class SwapTest(unittest.TestCase):
    def setUp(self):
        self.report = read(EVIDENCE / 'swap.json')
        self.rows = self.report['per_fit']

    def rehash(self):
        self.report['table_sha256'] = table_hash(self.rows)

    def test_original_report(self):
        self.assertEqual(len(audit(self.report)), 9)

    def test_original_four_conditions_unchanged(self):
        original = ('clean', 'camera_black', 'state_black', 'both_black')
        prior = {name: {k: cases[k] for k in original} for name, cases in self.rows.items()}
        self.assertEqual(table_hash(prior),
                         '5d2996ea64a0b45f1f5c67d0018bdeae5e9997ad7eb070c74c825f0e633f61c2')

    def test_isolate_one_camera_output_at_a_time(self):
        self.assertEqual(PATHS['speed_black'], (0, 0, 1))
        self.assertEqual(PATHS['bend_black'], (0, 1, 0))
        for case in ('speed_black', 'bend_black'):
            with self.subTest(case=case):
                saved = self.rows['full-367'].pop(case)
                self.rehash()
                with self.assertRaisesRegex(ValueError, 'Missing swap condition'):
                    audit(self.report)
                self.rows['full-367'][case] = saved

    def test_swapped_path_count_requires_same_subset(self):
        self.rows['full-367']['state_black'][0] = 43
        self.rehash()
        with self.assertRaisesRegex(ValueError, 'Pedal counts'):
            audit(self.report)

    def test_valid_counts_still_have_to_match_published_replay(self):
        self.rows['full-367']['clean'][0] -= 1
        self.rehash()
        with self.assertRaisesRegex(ValueError, 'Replay brake totals'):
            audit(self.report)

    def test_road_control_ignores_dreamer_input(self):
        for case in ('state_black', 'camera_black'):
            with self.subTest(case=case):
                values = self.rows['road-369'][case]
                previous = values[2]
                values[2] = 0.
                self.rehash()
                with self.assertRaisesRegex(ValueError, 'Road control'):
                    audit(self.report)
                values[2] = previous

    def test_unrecorded_edit(self):
        self.rows['full-368']['camera_black'][2] = 0.
        with self.assertRaisesRegex(ValueError, 'Changed table'):
            audit(self.report)


if __name__ == '__main__':
    unittest.main()

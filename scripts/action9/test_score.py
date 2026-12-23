"""Exercise paired scoring and failure rules without the model runtime."""
import json
import unittest

from scripts.action9.score import references, score, template, unique_fields
from scripts.action9.verify import OUT, read, active, direction, error, scores, validate_pair


def sample(value, length=32):
    curve = [[value, 0.]]*length
    return dict(offset=.35, pedal_delta=[.35]*8, clipped=0, control_failure=None,
                rejection=None, failure=None, physics=curve, motion=[curve], revised=[curve]*3,
                decoder=[curve]*3, augmented=[curve]*3)


class StudyTest(unittest.TestCase):
    def test_differencing_before_averaging(self):
        row = sample(1.)
        row['augmented'] = [[[v, 0.]]*32 for v in (-1., 1., 3.)]
        self.assertAlmostEqual(error(row, 'augmented'), 4/3)
        self.assertEqual(direction({'a': [row, sample(.99)]}, 8)['eligible'], 1)
        self.assertEqual(direction({'a': [row]}, 8)['hits']['augmented'], 1)

    def test_drives_have_equal_weight(self):
        groups = {'a': [sample(2.), sample(4., 4)], 'b': [sample(9.)]}
        self.assertEqual(scores(groups)[1]['zero'], 6.)
        self.assertEqual(scores(groups, step=8)[1]['zero'], 5.5)

    def test_both_failure_times_limit_the_pair(self):
        row = sample(1., 3)
        row['control_failure'] = {'step': 4, 'reason': 'offtrack'}
        row['failure'] = {'step': 5, 'reason': 'contact'}
        plan = dict(future_steps=32, pulse_steps=8, offsets=[-.35, .35], seeds=[1, 2, 3])
        validate_pair(row, plan)
        row['physics'].append([0., 0.])
        with self.assertRaises(ValueError):
            validate_pair(row, plan)

    def test_replay_rejected_only_above_tolerance(self):
        row = sample(1., 0)
        row.update(origin=80, rejection=dict(decision=70, max_speed_error_mps=1e-5,
                                            max_yaw_error_rad_s=0.))
        plan = dict(future_steps=32, pulse_steps=8, offsets=[-.35, .35], seeds=[1, 2, 3])
        with self.assertRaises(ValueError):
            validate_pair(row, plan)
        row['rejection']['max_speed_error_mps'] = 1.1e-5
        validate_pair(row, plan)
        self.assertFalse(active(row))

    def test_clipping(self):
        row = sample(1.)
        row['pedal_delta'] = [.1]*8
        self.assertTrue(active(row))
        row['pedal_delta'][0] = 0.
        self.assertFalse(active(row))


class PublicScorerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = references()
        cls.report = read(OUT / 'results.json')

    def test_zero_and_deterministic_motion(self):
        rows = template(self.pairs)
        self.assertEqual(len(rows), 140)
        for method in ('zero', 'motion'):
            if method == 'motion':
                for r in rows:
                    pair = self.pairs[r['drive'], r['origin'], r['offset']]
                    r['speed_kmh'] = [p[0] for p in pair['motion'][0]]
            result = score(rows[::-1], self.pairs)
            self.assertEqual(result['active'], 107)
            self.assertEqual(result['primary_speed_mae_kmh'],
                             self.report['summary']['primary'][method])
            self.assertEqual(result['all_valid_speed_mae_kmh'],
                             self.report['including_small']['primary'][method])

    def test_missing_repeated_extra_and_wrong_key(self):
        rows = template(self.pairs)
        for bad in (rows[:-1], [*rows, rows[0]], [*rows, dict(rows[0], origin=0)],
                    [*rows[1:], dict(rows[0], origin=1.5)]):
            with self.assertRaises(ValueError):
                score(bad, self.pairs)
        with self.assertRaises(ValueError):
            json.loads('{"origin":1,"origin":2}', object_pairs_hook=unique_fields)

    def test_malformed_curves_and_changed_pedals(self):
        rows = template(self.pairs)
        for wrong in ([0.]*31, [0.]*33, [float('nan')]*32, [float('inf')]*32,
                      [False]*32, [['0']]*32):
            with self.assertRaises(ValueError):
                score([dict(rows[0], speed_kmh=wrong), *rows[1:]], self.pairs)
        with self.assertRaises(ValueError):
            score([dict(rows[0], pedal_delta=[]), *rows[1:]], self.pairs)


if __name__ == '__main__':
    unittest.main()

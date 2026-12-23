"""The public checks must reject cherry-picked, mislabelled and invalid trials."""
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.closed9 import compare
from scripts.closed9.verify import PLAN, REPLAY, REPORT, read, score, tracks


class CheckResults(unittest.TestCase):
    def setUp(self):
        self.rows = read(REPORT)['attempts']
        self.weights = read(REPLAY)['weights_sha256']
        self.plan = read(PLAN)
        self.routes = tracks()

    def reject(self, rows):
        with self.assertRaises(ValueError):
            score(rows, self.weights, self.routes, self.plan)

    def test_missing_duplicate_and_substituted_trials(self):
        self.reject(self.rows[:-1])
        self.reject(self.rows[1:] + [self.rows[1]])
        self.rows[0]['weights_sha256'] = '0' * 64
        self.reject(self.rows)

    def test_false_finish_time_and_progress(self):
        failed = next(r for r in self.rows if not r['native_valid_lap'])
        for key, value in [('native_valid_lap', True), ('native_lap_ms', 1),
                           ('timed_pct', 190), ('native_ticks', 0), ('smoke', True)]:
            with self.subTest(key=key), patch.dict(failed, {key: value}):
                self.reject(self.rows)

    def test_finish_with_contact(self):
        row = next(r for r in self.rows if r['native_valid_lap'])
        row['contact_s'] = .002
        self.reject(self.rows)

    def test_cli_summarizes_each_driver_in_prescribed_order(self):
        for idx, seed in enumerate(self.plan['fit_seeds']):
            order = self.plan['arms'][idx:] + self.plan['arms'][:idx]
            rows = [next(r for r in self.rows if r['arm'] == arm and r['road'] == 'rise'
                         and r['fit_seed'] == seed) for arm in order]
            with patch.object(compare, 'read', side_effect=[self.plan, *rows]), \
                    patch.object(compare.subprocess, 'run') as run, \
                    patch('sys.stdout', new_callable=StringIO) as output:
                compare.compare(Path('logs'), Path('weights'), seed, 'rise')
                commands = [call.args[0] for call in run.call_args_list]
                self.assertEqual([c[c.index('--arm') + 1] for c in commands], order)
                for arm in order:
                    self.assertIn(compare.NAMES[arm], output.getvalue())

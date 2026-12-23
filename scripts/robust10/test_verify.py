"""Unit tests for the live outage scorer. The trial rows here are synthetic."""
from unittest import TestCase
from unittest.mock import patch

from scripts.robust10.verify import (ARMS, FREEZE, PLAN, SEEDS, TRACK, compare, read, reached,
                                    score, verify_freeze)


class LiveScores(TestCase):
    def test_unmatched_training_records(self):
        frozen = read(FREEZE)
        verify_freeze(self.plan, frozen)
        for field in ('model_sha256', 'training_sha256'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_freeze(self.plan, {**frozen, field: '1'*64})

    def setUp(self):
        self.plan = read(PLAN)
        self.freeze = dict(source_commit='a'*40, plan_sha256='b'*64, model_sha256='c'*64,
                           weights_sha256={str(s): str(s).zfill(64) for s in SEEDS})
        self.rows = [self.trial(a, s, case) for a in ARMS for s in SEEDS for case in self.plan['cases']]

    def trial(self, arm, seed, case):
        events = [dict(e, detected=e['steps']) for e in case['events']]
        steps = sum(e['steps'] for e in events)
        return dict(arm=arm, fit_seed=seed, case=case['case'], source_commit='a'*40,
                    plan_sha256='b'*64, weights_sha256=self.freeze['weights_sha256'][str(seed)],
                    model_sha256='c'*64 if arm in ('robust', 'memory') else None,
                    smoke=False, trace_sha256='d'*64, policy_seed=1, environment_seed=1,
                    renderer='example', actions=3000, native_ticks=60000, simulation_seconds=120,
                    current_fidelity_verified=True, legacy_sky_profile=False,
                    crossed_start=True, on_road_from_reset_m=5540, on_road_timed_m=5340,
                    timed_pct=100, native_lap_ms=110000, sector_ms=[30000, 40000, 40000],
                    off_track_s=0., contact_s=0., first_failure_tick=None,
                    native_valid_lap=True, termination_reason='lap_complete', events=events,
                    fault_steps=steps, detected_fault_steps=steps, detected_clean_steps=0, **TRACK)

    def evaluate(self):
        return score(self.rows, self.plan, self.freeze)

    def test_tie_and_missing_or_duplicate_trial(self):
        result = self.evaluate()
        self.assertEqual(result['more_finishes'], 'tie')
        self.assertEqual(result['memory_vs']['fallback']['pairs'], 30)
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.evaluate()
        self.rows.append(self.rows[0])
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_completion_beats_conditional_pace(self):
        fallback = next(r for r in self.rows if r['arm'] == 'fallback' and r['case'] == 1)
        first = fallback['events'][0]
        steps = first['start']+1
        first.update(steps=1, detected=0)
        fallback.update(actions=steps, native_ticks=steps*20, simulation_seconds=steps*.04,
                        on_road_from_reset_m=734, on_road_timed_m=534.017, timed_pct=10,
                        native_valid_lap=False, native_lap_ms=None, sector_ms=None,
                        termination_reason='collision', contact_s=.002, first_failure_tick=steps*20,
                        events=[first], fault_steps=1, detected_fault_steps=0)
        for row in self.rows:
            if row['arm'] == 'memory' and row['case'] > 0:
                row.update(native_lap_ms=111100, sector_ms=[31100, 40000, 40000])
        result = self.evaluate()
        self.assertEqual(result['more_finishes'], 'memory')
        pair = result['memory_vs']['fallback']
        self.assertEqual((pair['both_valid'], pair['candidate_only'], pair['reference_only']),
                         (29, 1, 0))
        self.assertEqual(pair['median_delta_pct'], 1)
        self.assertEqual(pair['reference_faster'], 29)
        self.assertEqual(result['by_arm']['fallback']['faults']['reached_events'], 117)

    def test_no_time_when_neither_finishes(self):
        failed = dict(native_valid_lap=False, native_lap_ms=None)
        pair = compare([(failed, failed)])
        self.assertEqual(pair['neither'], 1)
        self.assertIsNone(pair['median_delta_ms'])
        self.assertIsNone(pair['median_delta_pct'])

    def test_reached_does_not_count_terminal_or_future_steps(self):
        events = [dict(kind='stuck', start=10, steps=8), dict(kind='black', start=20, steps=4)]
        self.assertEqual(reached(events, 10), [])
        self.assertEqual(reached(events, 11), [dict(kind='stuck', start=10, steps=1)])
        self.assertEqual(reached(events, 20), events[:1])

    def test_wrong_inputs_contacts_and_clock(self):
        row = next(r for r in self.rows if r['arm'] == 'memory' and r['case'] == 1)
        for name, value in [('weights_sha256', 'd'*64), ('model_sha256', None),
                            ('environment_seed', 2), ('source_commit', 'e'*40), ('smoke', True),
                            ('off_track_s', .002), ('sector_ms', [0, 30000, 80000]),
                            ('sector_ms', [20000, 40000, 40000]), ('native_ticks', 50000),
                            ('timed_pct', 50), ('renderer', 'different'), ('detected_clean_steps', -1)]:
            with self.subTest(name=name), patch.dict(row, {name: value}), self.assertRaises(ValueError):
                self.evaluate()

    def test_wrong_fault_or_detection(self):
        row = next(r for r in self.rows if r['case'] == 1)
        for name, value in [('start', 0), ('detected', 100), ('steps', 1), ('kind', 'unknown')]:
            with self.subTest(name=name), patch.dict(row['events'][0], {name: value}), \
                    self.assertRaises(ValueError):
                self.evaluate()

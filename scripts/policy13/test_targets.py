"""Check offline teacher alignment, correction signs and limits without the game."""
import unittest

import numpy as np

from .targets import commands, diagnostics


def straight(speed=40., offset=0., slope=0., episode=10):
    x = np.array([[8., 16., 32.]], np.float32)
    return dict(episode=np.array([episode], np.int8),
                proprio=np.array([[speed, 0.]], np.float32),
                speed=np.array([speed], np.float32),
                bend=np.zeros(1, np.float32),
                line=offset + slope * x, longitudinal=x,
                valid=np.ones_like(x, dtype=bool),
                lookahead_speed=np.full_like(x, speed),
                lateral_offset=np.array([offset], np.float32),
                action=np.array([[.1, .7]], np.float32))


class TestRecoveryCommands(unittest.TestCase):
    def test_direct_commands_include_launch(self):
        for ep in [2, 3, 4, 30, 31, 32, 33]:
            data = straight(speed=4.8, episode=ep)
            data['bend'][:] = .35
            data['proprio'][:, 1] = .2
            self.assertEqual(commands(data).dtype, np.float32)
            np.testing.assert_array_equal(commands(data), data['action'])

    def test_correct_toward_line_not_learner_action(self):
        right = straight(offset=3.)
        first = commands(right)
        self.assertGreater(first[0, 0], 0.)
        right['action'].fill(np.nan)
        np.testing.assert_array_equal(first, commands(right))
        del right['action']
        np.testing.assert_array_equal(first, commands(right))
        np.testing.assert_allclose(first * [-1, 1], commands(straight(offset=-3.)))

    def test_countersteer_and_cut_power(self):
        row = straight()
        spin = commands(row, np.array([[40., 1.2]]))
        self.assertLess(spin[0, 0], 0.)
        self.assertEqual(spin[0, 1], 0.)
        np.testing.assert_allclose(spin * [-1, 1], commands(row, np.array([[40., -1.2]])))
        self.assertLess(commands(row, np.array([[48., 1.2]]))[0, 1], 0.)

    def test_heading_correction_and_turn_symmetry(self):
        right = straight(slope=.15)
        left = straight(slope=-.15)
        a = commands(right)
        self.assertGreater(a[0, 0], 0.)
        self.assertLess(a[0, 1], commands(straight())[0, 1])
        np.testing.assert_allclose(a * [-1, 1], commands(left))
        # Constant-curvature arc to second order has zero heading error.
        arc = straight()
        arc['line'] = .002 * arc['longitudinal']**2
        arc['bend'].fill(.4)
        self.assertAlmostEqual(diagnostics(arc)['heading_error'][0], 0.)
        self.assertGreater(commands(arc)[0, 0], 0.)

    def test_preview_and_speed_feedback(self):
        row = straight()
        row['lookahead_speed'][0] = [35., 30., 22.]
        self.assertLess(commands(row)[0, 1], 0.)
        for ep in [2, 10, 32]:
            row = straight(episode=ep)
            self.assertGreater(commands(row, [[10., 0.]])[0, 1], 0.)
            self.assertLess(commands(row, [[48., 0.]])[0, 1], 0.)

    def test_reasonable_launch_and_bounded_correction(self):
        row = straight(speed=4.8)
        self.assertGreater(commands(row)[0, 1], .7)
        for speed in (6., 25., 65., 85.):
            row = straight(speed=speed, offset=8., slope=.4)
            d = diagnostics(row)
            self.assertLessEqual(abs(d['correction'][0]) * speed**2, 12.0001)
            self.assertTrue(np.all(np.abs(commands(row)) <= 1.))

    def test_mixed_provenance_and_permutation(self):
        rows = [straight(episode=2), straight(offset=-3.), straight(episode=30)]
        batch = {k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
        order = [1, 2, 0]
        target = np.concatenate([commands(rows[i]) for i in order])
        np.testing.assert_array_equal(commands({k:x[order] for k,x in batch.items()}), target)

    def test_speed_cannot_release_spin_limit(self):
        row = straight(speed=40.)
        row['bend'].fill(1.6)
        grid = np.arange(8., 56., 1., dtype=np.float32)
        for yaw in (-.8, .8):
            inputs = {k:np.repeat(x, len(grid), axis=0) for k, x in row.items()}
            mot = np.column_stack((grid, np.full_like(grid, yaw)))
            self.assertTrue((np.diff(commands(inputs, mot)[:, 1]) <= 0).all())

    def test_bad_data(self):
        for k in ['valid', 'longitudinal', 'lookahead_speed']:
            row = straight()
            row[k][0, 1] = 0
            with self.assertRaises(ValueError):
                commands(row)
        with self.assertRaises(ValueError):
            commands(straight(episode=1))
        for motion in ([-1., 0.], [[-1., 0.]], [[np.nan, .1]]):
            with self.assertRaises(ValueError):
                commands(straight(), motion)

"""Local behavior checks for the frozen driver experiments."""
import unittest
import numpy as np

from .check import movement
from .control import ARMS, command
from .score import matched, pairs
from .target import target


class Controls(unittest.TestCase):
    def test_stock_and_reset(self):
        raw = np.array([-.5, .8], np.float32)
        for arm in ARMS:
            self.assertTrue(np.array_equal(command(arm, raw, None, [42, .2]), raw))
        saved = raw.copy()
        action = command('stock', raw, [.4,-.3], [48, .2])
        action[0] = 0.
        np.testing.assert_array_equal(raw, saved)

    def test_brake_and_turn(self):
        for arm in ARMS:
            for previous in [-.15, 0., 1.]:
                action = command(arm, [.4,-.5], [.1,previous], [44,.2])
                np.testing.assert_array_equal(action, np.float32([.4,-.5]))
            self.assertEqual(command(arm, [0.,0.], [.1,-1.], [44,.2])[1], 0.)
            self.assertGreater(command(arm, [0.,.6], [.1,-1.], [44,.2])[1], 0.)

    def test_small_changes_and_boost(self):
        values = [command(arm, [.05,.4], [0.,0.], [40,0.]) for arm in ARMS]
        self.assertLess(values[1][0], values[0][0])
        self.assertLess(values[1][1], values[0][1])
        self.assertLess(values[1][1], values[2][1])
        self.assertLess(values[2][1], values[3][1])
        for arm in ARMS:
            self.assertTrue(np.max(np.abs(command(arm,[1.,1.],[1.,1.],[50,0.])))<=1.)
            with self.assertRaises(ValueError):
                command(arm,[np.nan,0.],None,[50,0.])

    def test_100ms(self):
        u = np.array([[i/100., -i/100.] for i in range(101)])
        np.testing.assert_allclose(movement(u)['mean_abs_100ms'], [.5, .5])

    def test_visual_target(self):
        self.assertEqual(target(8., None, .1), 8.)
        self.assertAlmostEqual(target(50., None, .1), 55.)
        self.assertEqual(target(2., 10., .1), 2.)
        self.assertTrue(10. < target(11., 10., 0.) < 11.)


class Comparison(unittest.TestCase):
    def test_failed_lap_never_paired(self):
        fixed = dict(renderer='test', policy_seed=1, actions=200, reproduced_actions=200,
                     environment_seed=1, game_commit='a', track_sha256='b', smoke=False,
                     weights_sha256='c', driver='gain-1.12')
        failure = dict(**fixed, arm='stock', native_valid_lap=False, native_lap_ms=None)
        finish = dict(**fixed, arm='filtered', native_valid_lap=True, native_lap_ms=100000,
                      timed=dict(mean_abs_100ms=[.1,.4]))
        names = ['stock','filtered']
        report = pairs(matched([failure, finish], names), names)
        self.assertEqual(report['filtered']['finishes'], 1)
        self.assertEqual(report['filtered']['paired_finishes'], 0)
        self.assertIsNone(report['filtered']['paired_lap_median'])
        for rows in [[finish], [failure,finish,finish], [failure,dict(finish,renderer='other')],
                     [failure,dict(finish, reproduced_actions=199)], [failure,dict(finish,smoke=True)]]:
            with self.assertRaises(ValueError):
                matched(rows, names)

"""Check input isolation and replay invariants without running a game."""
import unittest

import numpy as np

from scripts.evidence.audit_game import ENVIRONMENT
from .roads import TEST, PILOT, decide, identity, layout, score


class RoadTests(unittest.TestCase):
    def test_unseen_parents(self):
        specs = [layout(seed) for seed in (*TEST, PILOT)]
        self.assertEqual(len({s['parent_id'] for s in specs}), 3)
        self.assertEqual([s['split'] for s in specs], ['test', 'test', 'train'])
        self.assertTrue(all(s['variant'] == 0 and not s['mirror'] for s in specs))

    def test_no_privileged_channels_or_postprocessing(self):
        image = np.zeros((64, 64, 3), np.uint8)
        motion = np.array([29., -.2], np.float32)
        requested = np.array([-.3, .83], np.float32)

        def driver(carry, obs):
            self.assertEqual(carry, 'in')
            self.assertEqual(set(obs), {'image', 'proprio', 'reward', 'is_first',
                                        'is_last', 'is_terminal'})
            np.testing.assert_array_equal(obs['image'], image[None])
            np.testing.assert_array_equal(obs['proprio'], motion[None])
            self.assertEqual(obs['reward'][0], 0.)
            self.assertTrue(obs['is_first'][0])
            self.assertFalse(obs['is_last'][0] or obs['is_terminal'][0])
            return 'out', {'action': requested[None]}, None

        carry, action = decide(driver, 'in', image, motion, True)
        self.assertEqual(carry, 'out')
        np.testing.assert_array_equal(action, requested)
        for bad in (np.nan, np.inf, 1.01):
            requested[0] = bad
            with self.assertRaisesRegex(ValueError, 'Bad command'):
                decide(driver, 'in', image, motion, True)

    def test_unpaired_model_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Candidate requires'):
            identity(None, .5)
        with self.assertRaisesRegex(ValueError, 'Candidate requires'):
            identity('missing', None)

    def test_teacher_or_modified_conditions_rejected(self):
        meta = dict(seed=TEST[0], track_id='example')
        row = dict(action=[0.,0.], info=dict(track_id='example', seed=1, initial_speed_mps=5,
                                           max_steps=6500), state=dict())
        for key, bad in [('seed',2), ('max_steps',25), ('initial_speed_mps',10), ('track_id','other')]:
            wrong = dict(row, info={**row['info'], key:bad})
            with self.assertRaisesRegex(ValueError, 'Wrong settings'):
                score([row, wrong], meta)
        with self.assertRaisesRegex(ValueError, 'Unexpected terminal'):
            score([row, dict(row, action=[.5,.1])], meta)
        teacher = dict(row, state=dict(episode_id=1), info=dict(
            row['info'], environment=ENVIRONMENT, track_length_m=2450, native_run_id=1,
            mode='agent', controller_kind='external_agent', teacher_enabled=True))
        with self.assertRaisesRegex(ValueError, 'teacher permission'):
            score([teacher, teacher], meta)

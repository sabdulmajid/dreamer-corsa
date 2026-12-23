"""Protect the actor input ablations and the paired replay calculation."""
import numpy as np
import pytest

from corsa_env.env import CorsaEnv
from corsa_learning.common import parser, configuration, agent_for
from corsa_learning.policy import executed_action_carry
from corsa_learning.sequence_data import Episode
from corsa_learning.visual_actor import VARIANT, camera_init
from scripts.memory9.policy import MemoryPolicy
from scripts.memory9.score import blackout, blocks
from scripts.memory9.train import features_by_arm, reset_history
from scripts.memory9.verify import COLUMNS, aggregate


def test_remove_history_and_dark_windows_do_not_modify_teacher_record():
    episode = Episode(dict(image=np.ones((11, 2, 2, 3), np.uint8), action=np.ones((11, 2)),
                           proprio=np.ones((11, 2)), is_first=np.arange(11) == 0),
                      np.ones(11, bool), 0, 0)
    reset, = reset_history([episode])
    assert reset.data['is_first'].all() and not reset.data['action'].any()
    assert episode.data['is_first'].sum() == 1 and episode.data['action'].all()
    dark, mask = blackout(episode, width=4, count=2)
    np.testing.assert_array_equal(np.flatnonzero(mask), [2, 3, 6, 7])
    np.testing.assert_array_equal(np.where(dark.data['image'][:, 0, 0, 0] == 0)[0], [2, 3, 6, 7])
    assert episode.data['image'].all()
    assert all(dark.data[k] is episode.data[k] for k in ('proprio', 'action', 'is_first'))


def test_aggregate_preserves_partial_blocks_pairing_and_command_range():
    plan = dict(training=dict(fit_seeds=[1, 2]), arms=['full', 'road', 'reset'],
                replay=dict(block_length=4, black_frames=2))
    target = np.zeros((5, 2))
    rows = []
    for seed in (1, 2):
        for arm in plan['arms']:
            clean = target.copy()
            clean[-1, 0] = seed * .5 if arm == 'full' else 0.
            dark = target.copy()
            dark[2:4, 1] = -.25
            for row in blocks(seed, arm, target, clean, dark, 4, np.array([0, 0, 1, 1, 0], bool)):
                rows.append(dict(zip(COLUMNS, row, strict=True)))
    result = aggregate(rows, plan, 5)
    assert result['window_frames'] == 2
    assert result['mean']['full'] == pytest.approx([.15, 0, 0, 0, 0, .25])
    assert result['full_minus_reset'] == pytest.approx([.15, 0, 0, 0, 0, 0])
    for invalid in (rows[:-1], rows + rows[:1], [dict(rows[0], pedal=float('nan')), *rows[1:]],
                    [dict(rows[0], window_frames=0), *rows[1:]]):
        with pytest.raises(ValueError):
            aggregate(invalid, plan, 5)


def test_only_recurrent_actor_uses_history_at_fixed_observation_and_sampling_seed(tmp_path):
    args = parser('test').parse_args(['--logdir', str(tmp_path), '--backend', 'mock',
                                      '--model', 'debug', '--platform', 'cpu'])
    env = CorsaEnv(backend='mock')
    agent = agent_for(configuration(args), env)
    obs = env.step({'reset': True, 'action': [0, 0]})
    env.close()
    batch = {k: v[None] for k, v in obs.items()}
    batch['is_first'] = np.array([False])
    size = agent.policy_params['pol/mlp/linear0/kernel'].shape[0]
    adapter = dict(variant=VARIANT, camera=camera_init(1),
                   projection=np.random.default_rng(0).normal(size=(6, size)).astype(np.float32))
    initial = agent.init_policy(1)
    active, _, _ = MemoryPolicy(agent, adapter, 'full')(initial, batch)
    altered = executed_action_carry(active, np.array([[1., -1.]], np.float32))
    for arm in ('full', 'reset', 'road'):
        policy = MemoryPolicy(agent, adapter, arm)
        outputs = []
        for state in (initial, altered):
            with agent.n_actions.lock:
                agent.n_actions.value = 10
            _, actions, _ = policy(state, batch)
            outputs.append(actions['action'])
        assert np.array_equal(*outputs) == (arm != 'full')
        assert not batch['is_first'][0]

    # The two training histories differ only at action 2. The model cannot see
    # this command until the observation at time 3.
    def episode(command):
        data = {k: np.repeat(v, 5, axis=0) for k, v in batch.items()}
        data['is_first'][0] = True
        data['action'] = np.zeros((5, 2), np.float32)
        data['action'][2] = command
        return Episode(data, np.ones(5, bool), 0, 0)

    first = [episode([1., 0.])]
    other = [episode([-1., 0.])]
    arms = dict(features_by_arm(agent, first, adapter['camera'], 123))
    changed = dict(features_by_arm(agent, other, adapter['camera'], 123))
    assert not arms['road'][0].any()
    np.testing.assert_array_equal(arms['reset'][0], changed['reset'][0])
    np.testing.assert_array_equal(arms['full'][0][:3], changed['full'][0][:3])
    assert not np.array_equal(arms['full'][0][3], changed['full'][0][3])


def test_blackout_braking_requires_negative_pedal_and_matches_teacher_rows():
    plan = dict(training=dict(fit_seeds=[1]), arms=['full', 'road', 'reset'],
                replay=dict(block_length=4, black_frames=3))
    target = np.zeros((4, 2))
    target[:, 1] = [-1., .5, -.000001, 0.]
    missing = target.copy()
    missing[:, 1] = [-1., 1., .99, .98]
    rows = []
    for arm in plan['arms']:
        row, = blocks(1, arm, target, target, missing, 4, np.array([False, True, True, True]))
        rows.append(dict(zip(COLUMNS, row, strict=True)))
    counts = aggregate(rows, plan, 4)['posthoc_brakes']
    assert counts['teacher_brakes'] == 2 and counts['windows_with_brakes'] == 1
    assert counts['window_brakes'] == counts['window_coasts'] == counts['window_throttle'] == 1
    assert counts['per_fit']['full-1'] == dict(actor_brakes=2, clean_hits=1, black_hits=0,
        black_high_brake=1, black_high_other=1, min_black_pedal=.99)
    rows[1]['min_black_pedal'] = .98
    with pytest.raises(ValueError, match='minimum'):
        aggregate(rows, plan, 4)

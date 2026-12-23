"""CPU tests for forecasting, carry alignment, masking and archive validation."""
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from corsa_env.env import CorsaEnv
from corsa_learning.common import agent_for, configuration
from corsa_learning.visual_actor import VARIANT, camera_init
from scripts.memory9.policy import MemoryPolicy
from scripts.robust10.fit import examples, initialize
from scripts.robust10.model import (HORIZON, RSSM, SCALE, RobustPolicy, bounded_forecast,
                                    inputs, load_weights, predict)


def test_training_never_crosses_a_reset_or_uses_a_future_input():
    n = HORIZON + 2
    labels = np.repeat(np.arange(2*n, dtype=np.float32)[:, None], 2, axis=1)
    labels[n:] += 1000
    states = np.repeat(labels[:, :1], RSSM, axis=1)
    (lat, road, speed), targets = examples(states, labels, labels, [n, 2*n])
    anchors = [0, 1, n, n + 1]
    np.testing.assert_array_equal(lat, states[anchors])
    np.testing.assert_array_equal(road, labels[anchors])
    np.testing.assert_array_equal(speed, labels[anchors])
    horizons = np.arange(1, HORIZON + 1)
    np.testing.assert_allclose(targets * SCALE, np.broadcast_to(horizons[None, :, None], targets.shape))
    labels[HORIZON] += 10
    updated, shifted = examples(states, labels, labels, [n, 2*n])
    for before, after in zip((lat, road, speed), updated):
        np.testing.assert_array_equal(before, after)
    assert not np.array_equal(shifted, targets)


def test_only_memory_repair_receives_recurrent_features():
    road, speed, state = jax.device_put((np.ones((1, 2), np.float32),
                                        np.zeros((1, 2), np.float32),
                                        np.ones((1, RSSM), np.float32)))
    params = jax.device_put(initialize())
    with jax.transfer_guard('allow'):
        for memory in [True, False]:
            a, b = [inputs(road, speed, s, memory) for s in (state, -state)]
            np.testing.assert_array_equal(jax.device_get(a[:, :4]), jax.device_get(b[:, :4]))
            first, second = jax.device_get((predict(params, a), predict(params, b)))
            assert np.array_equal(first, second) != memory


def test_guard_changes_only_unreliable_estimates():
    current = np.array([.5, 14.], np.float32)
    zeros = np.zeros((HORIZON, 2), np.float32)
    np.testing.assert_array_equal(bounded_forecast(current, zeros), np.tile(current, (HORIZON, 1)))
    values = bounded_forecast(current, zeros + 1e6)
    np.testing.assert_allclose(values[0], [1.04, 16.9])
    assert values[-1, 0] <= 7.5 and values[-1, 1] <= 65


def bundle(path):
    arrays = {f'{name}/{k}': v for name in ('anchor', 'memory') for k, v in initialize().items()}
    np.savez(path, **arrays)
    return arrays


def test_reject_unexpected_or_nonfinite_weights(tmp_path):
    path = tmp_path / 'forecast.npz'
    arrays = bundle(path)
    np.savez(path, **arrays, other=np.ones(10))
    with pytest.raises(ValueError):
        load_weights(path, True)
    arrays['memory/b1'][0] = np.nan
    np.savez(path, **arrays)
    with pytest.raises(ValueError):
        load_weights(path, True)


def test_repair_keeps_clean_path_and_executes_the_returned_action(tmp_path):
    path = tmp_path / 'forecast.npz'
    bundle(path)
    env = CorsaEnv(backend='mock')
    cfg = configuration(SimpleNamespace(model='size1m', logdir=tmp_path, seed=1,
                                        platform='cpu', batch_size=8, batch_length=64))
    agent = agent_for(cfg, env)
    obs = env.step(dict(reset=True, action=np.zeros(2, np.float32)))
    env.close()
    batch = {k: v[None] for k, v in obs.items()}
    batch['image'] = np.random.default_rng(9).integers(0, 256, (1, 64, 64, 3), dtype=np.uint8)
    initial = agent.init_policy(1)
    size = agent.policy_params['pol/mlp/linear0/kernel'].shape[0]
    adapter = dict(variant=VARIANT, camera=camera_init(1),
                   projection=np.random.default_rng(0).normal(size=(6, size)).astype(np.float32))
    base = MemoryPolicy(agent, adapter, 'full')
    with agent.n_actions.lock:
        agent.n_actions.value = 100
    _, clean, _ = base(initial, batch)
    for memory in (True, False):
        policy = RobustPolicy(base, path, memory)
        # An identical initial state and RNG counter must give the exact base action.
        with agent.n_actions.lock:
            agent.n_actions.value = 100
        carry, action, _ = policy(initial, batch, False)
        np.testing.assert_array_equal(clean['action'], action['action'])
        stale = dict(batch, image=np.zeros_like(batch['image']), is_first=np.array([False]))
        for i in range(HORIZON+1):
            carry, action, _ = policy(carry, stale, True)
            np.testing.assert_array_equal(action['action'][0], jax.device_get(carry[3]['action'][0]))
            assert policy.last['age'] == i + 1 and policy.last['repaired']
            assert not np.any(stale['image'])
        assert action['action'][0, 1] <= 0
        carry, action, _ = policy(initial, {**stale, 'is_first': np.array([True])}, True)
        assert policy.last['age'] == 1 and not policy.last['repaired']
        assert action['action'][0, 1] <= 0

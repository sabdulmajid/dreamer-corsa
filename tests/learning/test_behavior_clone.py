"""Actor-only boundaries and recorded-action alignment; no driving claim."""
import json
from types import SimpleNamespace
import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import pytest
from corsa_learning import behavior_clone as bc
from embodied.jax import outs


@pytest.mark.parametrize('excluded', [[], [1]])
def test_feature_history_uses_executed_action_and_masks_terminal(tmp_path, monkeypatch, excluded):
    actions = np.array([[.1, .2], [-.4, .3], [.2, -.5], [0, 0]], np.float32)
    data = {'image': np.zeros((4, 64, 64, 3), np.uint8),
            'is_last': np.array([False, False, False, True]), 'action': actions}
    metadata = {'file': 'episode.npz', 'sha256': 'fixture', 'track_id': 'train_fixture',
                'track_split': 'train', 'steps': 3, 'valid_reference_lap': False,
                'bc_excluded_action_indices': excluded}
    monkeypatch.setattr(bc, 'dataset_episodes', lambda *_: iter([(metadata, data)]))
    manifest = {k: {} for k in ('profile', 'provenance', 'tracks')}
    manifest.update({k: 'fixture' for k in ('policy_source', 'controller_source_path',
        'controller_sha256', 'controller_helper_sha256')})
    (tmp_path / 'dataset.json').write_text(json.dumps(manifest))
    class Agent:
        obs_space = {'image': None, 'is_last': None}
        config = SimpleNamespace(seed=7)
        n_actions = elements.Counter(123)
        previous = []
        def init_policy(self, _):
            return ({}, {}, {}, {'action': [jax.device_put(np.zeros(2, np.float32))]})
        def policy(self, carry, obs, mode):
            prior = np.asarray(jax.device_get(carry[3]['action'][0]))
            self.previous.append(prior)
            self.n_actions.increment()
            posterior = {'deter': [jax.device_put(prior)],
                         'stoch': [jax.device_put(np.ones((1, 2), np.float32))]}
            return ({}, posterior, {}, {'action': [jax.device_put(np.ones(2, np.float32))]}), {}, {}
    agent = Agent()
    cache, metadata = bc.frozen_features(agent, tmp_path, 3)
    np.testing.assert_array_equal(agent.previous[1:], actions[:-1])
    included = [i for i in range(3) if i not in excluded]
    np.testing.assert_array_equal(cache['action'], actions[included])
    np.testing.assert_array_equal(cache['observation_index'], included)
    for feature, observation in zip(cache['features'], included):
        np.testing.assert_array_equal(feature[:2], actions[observation-1] if observation else [0, 0])
    assert int(agent.n_actions) == 123
    assert metadata['terminal_rows_excluded'] and metadata['supervised_rows'] == len(included)
    assert metadata['excluded_forced_action_rows'] == len(excluded)
    assert metadata['observed_observations'] == 4 and metadata['action_transitions'] == 3
    assert metadata['episodes'][0]['bc_excluded_action_indices'] == excluded
    with pytest.raises(ValueError, match='No whole'):
        bc.frozen_features(agent, tmp_path, 2)
    assert int(agent.n_actions) == 123


def test_parameter_digest_includes_native_optimizer_but_excludes_actor():
    original = {'pol/kernel': np.zeros(2), 'dyn/kernel': np.ones(3), 'opt/pol/momentum': np.ones(2)}
    changed_actor = {**original, 'pol/kernel': np.ones(2)}
    assert bc.parameter_digest(original) == bc.parameter_digest(changed_actor)
    assert bc.parameter_digest(original, True) != bc.parameter_digest(changed_actor, True)
    assert bc.parameter_digest(original) != bc.parameter_digest({**original, 'opt/pol/momentum': np.zeros(2)})


def test_actor_nll_update_keeps_nonactor_values_unchanged():
    class Head(nj.Module):
        def __call__(self, x, bdims):
            weight = self.value('kernel', jnp.zeros, (2, 2))
            distribution = outs.Normal(jnp.tanh(x @ weight), .5)
            return {'action': outs.Agg(distribution, 1)}
    model = SimpleNamespace(pol=Head(name='pol'))
    features = jax.device_put(np.ones((4, 2), np.float32))
    targets = jax.device_put(np.full((4, 2), .2, np.float32))
    seed = jax.device_put(np.array([0, 7], np.uint32))
    initialize = nj.pure(lambda x: model.pol(x, 1)['action'].pred())
    params, _ = jax.jit(lambda x, key: initialize({}, x, seed=key, create=True))(features, seed)
    native = {**params, 'dyn/frozen': jax.device_put(np.ones(3, np.float32)),
              'opt/native_state': jax.device_put(np.ones(2, np.float32))}
    frozen = bc.parameter_digest(native)
    optimizer, update, loss = bc.actor_functions(model, 1e-2)
    state = jax.jit(optimizer.init)(params)
    initial, _ = loss(params, features, targets, seed)
    # One bounded software update is enough to test this loss's direction.
    params, state, metrics = update(params, state, features, targets, seed)
    final, _ = loss(params, features, targets, seed)
    assert float(jax.device_get(final)) < float(jax.device_get(initial))
    assert bc.finite_metrics(metrics)['gradient_norm'] > 0
    assert bc.parameter_digest({**native, **params}) == frozen


def test_nonfinite_metrics_are_rejected():
    with pytest.raises(FloatingPointError):
        bc.finite_metrics({'nll': np.nan})

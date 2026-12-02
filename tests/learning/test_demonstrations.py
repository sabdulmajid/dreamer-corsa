import json
import numpy as np
import pytest
import elements
import jax
from corsa_env.env import CorsaEnv
from corsa_learning.demonstrations import (dataset_episodes, executed_action_carry,
    import_replay, sha256, validate_episode, RECOVERY_SOURCE)
from corsa_learning.offline import copy_run
from corsa_learning.collect import train_manifests


@pytest.fixture
def dataset(tmp_path):
    spaces = CorsaEnv().obs_space
    data = {key: np.zeros((4, *space.shape), space.dtype) for key, space in spaces.items()}
    data['is_first'][0] = True
    data['is_last'][-1] = data['is_terminal'][-1] = True
    data['action'] = np.array([[.1, .2], [.2, -.3], [-.5, .6], [0, 0]], np.float32)
    np.savez_compressed(tmp_path / 'episode.npz', **data)
    states = [{'observation_index': i,
        'state': {'step_id': i, 'tick': 20*i, 'sim_time': .04*i,
            'requested_action': [0, 0] if not i else data['action'][i-1].tolist()},
        'info': {'track_id': 'oval_train_001', 'track_split': 'train',
            'mode': 'agent', 'controller_kind': 'external_agent'}} for i in range(4)]
    (tmp_path / 'states.json').write_text(json.dumps(states))
    episode = {'file': 'episode.npz', 'sha256': sha256(tmp_path / 'episode.npz'),
        'states_file': 'states.json', 'states_sha256': sha256(tmp_path / 'states.json'),
        'track_id': 'oval_train_001', 'track_split': 'train', 'steps': 3,
        'result': {'episode_complete': True}, 'valid_reference_lap': False}
    tracks = train_manifests(['oval_train_001'])
    episode['source_metadata'] = {'track': tracks['oval_train_001']}
    manifest = {'schema_version': 1, 'policy_source': 'privileged_reference_controller',
        'episodes': [episode], 'tracks': tracks, 'profile': {'fixture': True},
        'controller_source_path': 'test-fixture', 'controller_sha256': 'a' * 64,
        'controller_helper_sha256': 'b' * 64, 'provenance': {'fixture': True}}
    (tmp_path / 'dataset.json').write_text(json.dumps(manifest))
    return tmp_path, data, manifest, states


def test_demonstration_arrays_exclude_privileged_fields(dataset):
    _, data, _, _ = dataset
    assert validate_episode(data, CorsaEnv().obs_space) == 4
    with pytest.raises(ValueError, match='only native'):
        validate_episode({**data, 'map': np.zeros(4)}, CorsaEnv().obs_space)


def test_demonstration_validates_next_action_sidecar(dataset):
    path, _, manifest, states = dataset
    assert len(list(dataset_episodes(path, CorsaEnv().obs_space))) == 1
    states[2]['state']['requested_action'] = [.9, .9]
    (path / 'states.json').write_text(json.dumps(states))
    manifest['episodes'][0]['states_sha256'] = sha256(path / 'states.json')
    (path / 'dataset.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='next observation'):
        list(dataset_episodes(path, CorsaEnv().obs_space))


@pytest.mark.parametrize('field,value', [('track_split', 'test'),
    ('sha256', 'wrong'), ('result', {'episode_complete': False})])
def test_invalid_demo_manifest_rejected(dataset, field, value):
    path, _, manifest, _ = dataset
    manifest['episodes'][0][field] = value
    (path / 'dataset.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        list(dataset_episodes(path, CorsaEnv().obs_space))


def test_import_rejects_false_train_track_identity(dataset):
    path, _, manifest, _ = dataset
    manifest['tracks']['oval_train_001']['manifest_sha256'] = 'incorrect'
    (path / 'dataset.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='authoritative TRAIN'):
        list(dataset_episodes(path, CorsaEnv().obs_space))


def test_recovery_mask_is_verified_without_changing_actual_actions(dataset):
    path, data, manifest, states = dataset
    manifest['policy_source'] = RECOVERY_SOURCE
    manifest['collection'] = {'steering_perturbation': {'enabled': True}}
    manifest['episodes'][0]['bc_excluded_action_indices'] = [1]
    for index, row in enumerate(states):
        row.update(policy_source=RECOVERY_SOURCE, action_perturbed=index == 1,
            bc_target_valid=index in (0, 2),
            reference_action=None if index == 3 else data['action'][index].tolist())
    states[1]['reference_action'][0] = -.1  # Forced action differs; it is not an imitation target.
    (path / 'states.json').write_text(json.dumps(states))
    manifest['episodes'][0]['states_sha256'] = sha256(path / 'states.json')
    (path / 'dataset.json').write_text(json.dumps(manifest))
    loaded = list(dataset_episodes(path, CorsaEnv().obs_space))[0][1]
    np.testing.assert_array_equal(loaded['action'], data['action'])
    manifest['episodes'][0]['bc_excluded_action_indices'] = []
    (path / 'dataset.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='mask differs'):
        list(dataset_episodes(path, CorsaEnv().obs_space))


def test_executed_carry_changes_only_previous_action():
    original = ({'enc': 1}, {'latent': 2}, {'dec': 3},
                {'action': [jax.device_put(np.zeros(2, np.float32))]})
    actual = np.array([[.1, .2]], np.float32)
    result = executed_action_carry(original, actual)
    assert all(a is b for a, b in zip(original[:3], result[:3]))
    np.testing.assert_array_equal(jax.device_get(result[3]['action'][0]), actual[0])
    np.testing.assert_array_equal(jax.device_get(original[3]['action'][0]), np.zeros(2))


def test_import_posterior_uses_executed_actions_and_preserves_rng(dataset):
    path, data, _, _ = dataset
    class Agent:
        obs_space = CorsaEnv().obs_space
        n_actions = elements.Counter(123)
        previous = []
        def init_policy(self, batch):
            return ({}, {}, {}, {'action': [jax.device_put(np.zeros(2, np.float32))]})
        def policy(self, carry, obs, mode):
            self.n_actions.increment()
            self.previous.append(np.asarray(jax.device_get(carry[3]['action'][0])))
            # Deliberately differs from the executed reference action.
            carry = (*carry[:3], {'action': [jax.device_put(np.full(2, .75, np.float32))]})
            return carry, {'action': np.full((1, 2), .75)}, {'context': obs['proprio']}
    class Replay:
        rows = []
        def add(self, transition, worker):
            self.rows.append((transition, worker))
    agent, replay = Agent(), Replay()
    result = import_replay(agent, replay, path, max_steps=3)
    np.testing.assert_array_equal(agent.previous[1:], data['action'][:-1])
    np.testing.assert_array_equal([row['action'] for row, _ in replay.rows], data['action'])
    assert int(agent.n_actions) == 123
    assert result['imported_action_transitions'] == 3
    assert result['imported_observations'] == 4
    with pytest.raises(ValueError, match='whole demonstration'):
        import_replay(agent, replay, path, max_steps=2)
    assert int(agent.n_actions) == 123


def test_copy_run_preserves_source_and_rejects_overwrite(tmp_path):
    source, output = tmp_path / 'source', tmp_path / 'output'
    (source / 'ckpt').mkdir(parents=True)
    (source / 'replay').mkdir()
    for name in ('config.yaml', 'run.json', 'ckpt/latest', 'replay/test.npz'):
        (source / name).write_text('original')
    copy_run(source, output)
    (output / 'config.yaml').write_text('changed')
    assert (source / 'config.yaml').read_text() == 'original'
    with pytest.raises(ValueError, match='must not exist'):
        copy_run(source, output)
    with pytest.raises(ValueError, match='separate'):
        copy_run(source, source / 'nested')

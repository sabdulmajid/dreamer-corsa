import json
from pathlib import Path
import numpy as np
import pytest
from corsa_learning.collect import (OBSERVATION_KEYS, collect_episode, sha256,
                                    train_manifests, valid_reference_lap,
                                    SteeringPerturbation, PERTURBED_POLICY_SOURCE)
from corsa_learning.reference import POLICY_SOURCE, bounded_float32


class Environment:
    def __init__(self, mode='agent', split='train', fail_at=None):
        self.mode, self.split, self.fail_at = mode, split, fail_at
        self.calls = []

    def step(self, action):
        if action['reset']:
            self.index = 0
            control = np.zeros(2, np.float32)
        else:
            self.index += 1
            if self.index == self.fail_at:
                raise RuntimeError('Test camera failure')
            control = action['action']
            assert control.dtype == np.float32
            self.calls.append(control.copy())
        terminal = self.index == 3
        self.state = {'step_id': self.index, 'tick': self.index * 20,
            'sim_time': self.index * .04, 'requested_action': control.tolist()}
        self.info = {'mode': self.mode, 'controller_kind': 'external_agent',
            'track_id': 'oval_train_001', 'track_split': self.split,
            'action_clipped': False, 'lap_count': int(terminal), 'lap_valid': True,
            'termination_reason': 'lap_complete' if terminal else None,
            'completed_checkpoints': 16 if terminal else 0,
            'off_track_time_s': 0, 'wall_contact_time_s': 0}
        return {'image': np.full((64, 64, 3), self.index, np.uint8),
            'proprio': control.copy(), 'reward': np.float32(self.index),
            'is_first': np.bool_(self.index == 0), 'is_last': np.bool_(terminal),
            'is_terminal': np.bool_(terminal)}


class Reference:
    def control(self, state, info):
        return [0.123456789 + state['step_id'] * .1, -0.234567891], {'privileged_target': [1, 2, 3]}


def test_dataset_action_is_aligned_to_next_observation_and_terminal_is_zero():
    env = Environment()
    arrays, states, result = collect_episode(env, Reference())
    assert set(arrays) == set(OBSERVATION_KEYS) | {'action'}
    assert arrays['action'].dtype == np.float32
    np.testing.assert_array_equal(arrays['action'][:-1], arrays['proprio'][1:])
    np.testing.assert_array_equal(arrays['action'][:-1], env.calls)
    np.testing.assert_array_equal(arrays['action'][-1], np.zeros(2, np.float32))
    assert arrays['is_first'].tolist() == [True, False, False, False]
    assert arrays['is_last'].tolist() == [False, False, False, True]
    assert all(row['policy_source'] == POLICY_SOURCE for row in states)
    assert states[0]['privileged_control_diagnostic'] == {'privileged_target': [1, 2, 3]}
    assert result['valid_reference_lap'] and result['episode_complete']
    assert result['learned_driver'] is False and result['privileged'] is True


@pytest.mark.parametrize('mode,split', [('teacher', 'train'), ('agent', 'test'), ('agent', 'validation')])
def test_hidden_ai_and_nontrain_environment_are_rejected(mode, split):
    with pytest.raises(RuntimeError):
        collect_episode(Environment(mode=mode, split=split), Reference())


def test_failed_attempt_is_explicit_and_has_no_unmatched_final_action():
    arrays, _, result = collect_episode(Environment(fail_at=2), Reference())
    assert not result['episode_complete'] and not result['valid_reference_lap']
    assert result['termination_reason'] == 'incomplete_runtime_error'
    assert not arrays['is_last'][-1]
    np.testing.assert_array_equal(arrays['action'][-1], [0, 0])


def test_wall_limit_does_not_invent_terminal_flag_or_controller_action():
    arrays, states, result = collect_episode(Environment(), None, deadline=0)
    assert len(states) == 1 and result['steps'] == 0
    assert result['termination_reason'] == 'wall_time_cap'
    assert not result['episode_complete'] and not arrays['is_terminal'][-1]
    np.testing.assert_array_equal(arrays['action'][-1], [0, 0])


def test_alternating_steering_schedule_clips_steering_and_preserves_pedal():
    pulse = SteeringPerturbation(amplitude=.25, steps=2, interval=5, warmup=3, seed=1000)
    reference = np.array([.9, .123456789], np.float32)
    expected = {0: 0., 2: 0., 3: .25, 4: .25, 5: 0., 7: 0., 8: -.25,
                9: -.25, 10: 0., 13: .25}
    for index, delta in expected.items():
        action, actual_delta = pulse.apply(reference, index, 0)
        assert actual_delta == delta
        assert action.dtype == np.float32 and action[1] == reference[1]
        assert action[0] == np.float32(np.clip(reference[0] + np.float32(delta), -1, 1))
        assert pulse.apply(reference, index, 1)[1] == -delta
    assert pulse.policy_source == PERTURBED_POLICY_SOURCE
    assert SteeringPerturbation().policy_source == POLICY_SOURCE
    np.testing.assert_array_equal(SteeringPerturbation().apply(reference, 500, 0)[0], reference)


def test_collection_labels_forced_actions_and_keeps_actual_alignment():
    env = Environment()
    pulse = SteeringPerturbation(amplitude=.25, steps=1, interval=2, warmup=0, seed=0)
    arrays, states, result = collect_episode(env, Reference(), perturbation=pulse)
    np.testing.assert_array_equal(arrays['action'][:-1], arrays['proprio'][1:])
    assert [row['action_perturbed'] for row in states] == [True, False, True, False]
    assert [row['bc_target_valid'] for row in states] == [False, True, False, False]
    assert result['bc_excluded_action_indices'] == [0, 2]
    assert result['bc_excluded_action_count'] == 2
    assert all(row['policy_source'] == PERTURBED_POLICY_SOURCE for row in states)
    assert states[-1]['reference_action'] is None
    np.testing.assert_array_equal(states[1]['reference_action'], arrays['action'][1])
    assert result['valid_reference_lap']


def test_unexecuted_perturbed_action_is_not_a_target_or_exclusion():
    pulse = SteeringPerturbation(amplitude=.25, steps=1, interval=1, warmup=0)
    arrays, states, result = collect_episode(Environment(fail_at=2), Reference(), perturbation=pulse)
    assert result['bc_excluded_action_indices'] == [0]
    assert states[-1]['reference_action'] is None
    assert not states[-1]['action_perturbed'] and not states[-1]['bc_target_valid']
    np.testing.assert_array_equal(arrays['action'][-1], [0, 0])


@pytest.mark.parametrize('settings', [{'amplitude': np.nan}, {'amplitude': 1.1},
    {'amplitude': -.1}, {'steps': 0}, {'interval': 0}, {'steps': 13, 'interval': 12}, {'warmup': -1}])
def test_invalid_perturbation_settings_fail(settings):
    with pytest.raises(ValueError):
        SteeringPerturbation(**settings)


def manifest(root, track_id, split):
    folder = root / 'assets/tracks' / track_id
    folder.mkdir(parents=True)
    for name in ('track_data.json', 'track.glb'):
        (folder / name).write_bytes(b'test track asset')
    value = {'track_id': track_id, 'split': split, 'source_hash': 'test-source',
        'files': {name: sha256(folder / name) for name in ('track_data.json', 'track.glb')}}
    (folder / 'manifest.json').write_text(json.dumps(value))
    return folder


def test_train_manifest_and_asset_hashes_are_required(tmp_path):
    folder = manifest(tmp_path, 'train_track', 'train')
    result = train_manifests(['train_track'], tmp_path)
    assert result['train_track']['track_split'] == 'train'
    assert len(result['train_track']['manifest_sha256']) == 64
    (folder / 'track.glb').write_bytes(b'changed asset')
    with pytest.raises(ValueError, match='hash'):
        train_manifests(['train_track'], tmp_path)


@pytest.mark.parametrize('split', ['test', 'validation', 'unknown'])
def test_nontrain_manifest_is_rejected_before_collection(tmp_path, split):
    manifest(tmp_path, 'heldout', split)
    with pytest.raises(ValueError, match='TRAIN'):
        train_manifests(['heldout'], tmp_path)


@pytest.mark.parametrize('value', [[np.nan, 0], [0, np.inf], [1.1, 0], [0]])
def test_invalid_reference_control_is_rejected(value):
    with pytest.raises(ValueError):
        bounded_float32(value)


def test_invalid_reference_lap_is_not_success():
    env = Environment()
    arrays, states, _ = collect_episode(env, Reference())
    obs = {key: arrays[key][-1] for key in OBSERVATION_KEYS}
    info = states[-1]['info']
    for key, value in [('lap_valid', False), ('completed_checkpoints', 15),
                       ('off_track_time_s', .01), ('wall_contact_time_s', .01),
                       ('mode', 'teacher')]:
        assert not valid_reference_lap(obs, {**info, key: value})

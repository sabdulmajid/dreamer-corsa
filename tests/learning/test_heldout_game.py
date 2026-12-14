import copy
import hashlib
import json
from types import SimpleNamespace
import numpy as np
import pytest
from corsa_env import ROOT
from corsa_env.game import GameEnv
from corsa_env import game_profiles
from corsa_env.game_profiles import (HELDOUT_PROFILE, HELDOUT_TRACK, HELDOUT_TRACK_PROFILE,
    TRAIN_APP_COMMIT, validate_evaluation_profile, verify_heldout_app)
from corsa_learning.evaluate import validate_frozen_test
from test_game_collection import NativeBridge


class HeldoutBridge(NativeBridge):
    def __init__(self):
        super().__init__()
        self.methods = []

    def request(self, method, **params):
        self.methods.append(method)
        result = super().request(method, **params)
        if method != 'teacher_action':
            info = result['info']
            info.update(track_id=HELDOUT_TRACK, mode='agent', controller_kind='external_agent',
                teacher_enabled=False, teacher_recommendations_allowed=False,
                track_profile=dict(HELDOUT_TRACK_PROFILE), assets_ready=True)
            info['fidelity']['actual_track_id'] = HELDOUT_TRACK
        return result


@pytest.fixture
def heldout_env(monkeypatch):
    monkeypatch.setattr('corsa_env.game.verify_heldout_app', lambda path: {'fixture': True})
    bridge = HeldoutBridge()
    env = GameEnv(tracks=(HELDOUT_TRACK,), evaluation_profile=HELDOUT_PROFILE,
        game_app_root='fixture', bridge=bridge)
    return env, bridge


def test_heldout_reset_only_blocks_teacher_and_actions_before_transport(heldout_env):
    env, bridge = heldout_env
    obs = env.step({'action': np.zeros(2, np.float32), 'reset': True})
    assert obs['is_first'] and env.info['track_split'] == 'test'
    assert env.info['venue_id'] == 'spielberg'
    assert env.state['tick'] == 0
    with pytest.raises(RuntimeError, match='reference collection'):
        env.teacher_action()
    with pytest.raises(RuntimeError, match='reset only'):
        env.step({'action': np.zeros(2, np.float32), 'reset': False})
    assert bridge.methods == ['reset']
    with pytest.raises(ValueError, match='external evaluation only'):
        GameEnv(tracks=(HELDOUT_TRACK,), evaluation_profile=HELDOUT_PROFILE, mode='native_reference')
    with pytest.raises(ValueError, match='declared track'):
        GameEnv(tracks=(HELDOUT_TRACK,))  # Training/common factory cannot opt into test.


def test_heldout_metadata_requires_native_split_and_readiness(heldout_env):
    env, bridge = heldout_env
    raw = bridge.request('reset', seed=0, max_steps=3)
    raw['info']['track_profile']['split'] = 'train'
    with pytest.raises(RuntimeError, match='venue, layout, split'):
        env._validate(raw, True, np.zeros(2, np.float32))
    raw['info']['track_profile']['split'] = 'test'
    raw['info']['assets_ready'] = False
    with pytest.raises(RuntimeError, match='readiness'):
        env._validate(raw, True, np.zeros(2, np.float32))


@pytest.mark.parametrize('field,value', [('atmosphere_ready', False), ('blue_noise_ready', False),
    ('physical_sky_exists', False), ('physical_sky_showing', False), ('cloud_seed', 1)])
def test_first_observation_requires_original_ready_sky(heldout_env, field, value):
    env, bridge = heldout_env
    raw = bridge.request('reset', seed=0, max_steps=3)
    raw['info']['fidelity']['sky'][field] = value
    with pytest.raises(RuntimeError, match='physical sky'):
        env._validate(raw, True, np.zeros(2, np.float32))


def profile_pair():
    env = GameEnv(mode='native_reference', bridge=NativeBridge())
    env.step({'action': np.zeros(2, np.float32), 'reset': True})
    training = copy.deepcopy(env.profile)
    test = copy.deepcopy(training)
    test['track_id'] = test['fidelity']['actual_track_id'] = HELDOUT_TRACK
    test['fidelity']['authored_track_children'] += 1
    return training, test


def test_only_declared_track_fields_may_change():
    training, test = profile_pair()
    validate_evaluation_profile(training, training)
    validate_evaluation_profile(training, test, HELDOUT_PROFILE)
    with pytest.raises(ValueError):
        validate_evaluation_profile(training, test)


@pytest.mark.parametrize('field,value', [('camera', 'cockpit'), ('vehicle', 'lc25'),
    ('physics_dt', .004), ('action_dt', .08), ('new_field', 'undeclared')])
def test_non_track_profile_changes_are_rejected(field, value):
    training, test = profile_pair()
    test[field] = value
    with pytest.raises(ValueError, match='changed camera'):
        validate_evaluation_profile(training, test, HELDOUT_PROFILE)


@pytest.mark.parametrize('field,value', [('canvas_width', 640), ('actual_car_id', 'lc25'),
    ('configured_graphics', {'quality': 'medium'}), ('effective_graphics_plan', {'quality': 'medium'})])
def test_non_track_fidelity_changes_are_rejected(field, value):
    training, test = profile_pair()
    test['fidelity'][field] = value
    with pytest.raises(ValueError, match='changed camera'):
        validate_evaluation_profile(training, test, HELDOUT_PROFILE)


def test_control_setup_changes_are_rejected():
    training, test = profile_pair()
    test['driving_setup']['realism'] = 'arcade'
    with pytest.raises(ValueError, match='changed camera'):
        validate_evaluation_profile(training, test, HELDOUT_PROFILE)


def test_heldout_source_verifies_actual_file_content(tmp_path, monkeypatch):
    file = tmp_path / 'asset.bin'
    file.write_bytes(b'correct pinned content')
    monkeypatch.setattr(game_profiles, 'HELDOUT_FILES', {'asset.bin': hashlib.sha256(file.read_bytes()).hexdigest()})
    proof = verify_heldout_app(tmp_path)
    assert proof['observed_git_commit'] is None
    file.write_bytes(b'replacement content')
    with pytest.raises(ValueError, match='differs from its pin'):
        verify_heldout_app(tmp_path)


@pytest.fixture
def frozen_protocol(tmp_path):
    declared_path = ROOT / 'docs/protocols/actual-game-v2.json'
    args = SimpleNamespace(heldout_protocol=str(tmp_path / 'freeze.json'), backend='game',
        tracks=HELDOUT_TRACK, episodes=3, action_readout='mean', seed=271828,
        max_episode_steps=9000, initial_speed_mps=5., prediction_start_steps=[0, 400, 800, 1200, 1600, 2000],
        predictions=True, no_video=False, size=64)
    source = {'project_commit': 'c' * 40, 'simulator_commit': TRAIN_APP_COMMIT}
    run = {'backend': 'game', 'tracks': 'rwanda_official_short', 'source': source,
        'behavior_cloning_updates': 1000, 'training_source_segments': [{'source': source,
            'environment': {'backend': 'game'}, 'import': {'dataset_manifest_sha256': 'e' * 64}}]}
    evaluation_source = {'project_commit': 'd' * 40, 'project_has_uncommitted_changes': False}
    development = {'checkpoint_sha256': 'a' * 64, 'backend': 'game', 'action_readout': 'mean',
                   'evaluation': [{'track_id': 'rwanda_official_short'}]}
    development_path = tmp_path / 'rise-evaluation.json'
    development_path.write_text(json.dumps(development))
    freeze = {'schema_version': 1, 'status': 'frozen_before_test',
        'protocol_sha256': hashlib.sha256(declared_path.read_bytes()).hexdigest(),
        'checkpoint_sha256': 'a' * 64, 'checkpoint_id': 'checkpoint-001',
        'training_project_commit': 'c' * 40, 'evaluation_project_commit': 'd' * 40,
        'training_dataset_manifest_sha256': ['e' * 64], 'native_dreamer_update_count': 500,
        'imitation_update_count': 1000, 'selected_rise_development_result': {
            'track_id': 'rwanda_official_short', 'checkpoint_sha256': 'a' * 64,
            'sha256': hashlib.sha256(development_path.read_bytes()).hexdigest(), 'path': development_path.name}}
    (tmp_path / 'freeze.json').write_text(json.dumps(freeze))
    return args, run, evaluation_source, freeze


def check_freeze(fixture):
    args, run, source, _ = fixture
    return validate_frozen_test(args, run, 'a' * 64, 'checkpoint-001', 500, source)


def test_frozen_protocol_matches_actual_checkpoint_and_development_file(frozen_protocol):
    result = check_freeze(frozen_protocol)
    assert result['record']['checkpoint_sha256'] == 'a' * 64
    assert len(result['sha256']) == 64


@pytest.mark.parametrize('field,value', [('checkpoint_sha256', 'b' * 64),
    ('checkpoint_id', 'other'), ('protocol_sha256', 'f' * 64), ('native_dreamer_update_count', 501),
    ('imitation_update_count', 999), ('training_dataset_manifest_sha256', []),
    ('evaluation_project_commit', 'f' * 40)])
def test_frozen_identity_mismatch_rejected(frozen_protocol, field, value):
    args, _, _, freeze = frozen_protocol
    freeze[field] = value
    from pathlib import Path
    Path(args.heldout_protocol).write_text(json.dumps(freeze))
    with pytest.raises(ValueError):
        check_freeze(frozen_protocol)


@pytest.mark.parametrize('field,value', [('seed', 0), ('action_readout', 'sample'), ('episodes', 1),
    ('max_episode_steps', 10000), ('prediction_start_steps', [0]), ('no_video', True)])
def test_test_settings_cannot_change_after_predeclaration(frozen_protocol, field, value):
    setattr(frozen_protocol[0], field, value)
    with pytest.raises(ValueError, match='predeclared'):
        check_freeze(frozen_protocol)


def test_development_file_is_hashed_not_just_labelled(frozen_protocol):
    from pathlib import Path
    args, _, _, _ = frozen_protocol
    (Path(args.heldout_protocol).parent / 'rise-evaluation.json').write_text('{}')
    with pytest.raises(ValueError, match='frozen hash'):
        check_freeze(frozen_protocol)


def test_synthetic_or_test_history_rejected(frozen_protocol):
    frozen_protocol[1]['training_source_segments'][0]['source'] = {'simulator_commit': 'f' * 40}
    with pytest.raises(ValueError, match='Training history'):
        check_freeze(frozen_protocol)


def test_incomplete_evaluation_keeps_observations_without_a_false_finish(tmp_path):
    from corsa_learning.evaluate import save_incomplete_attempt, EvaluationStopped
    env = GameEnv(mode='native_reference', bridge=NativeBridge())
    action = {'action': np.zeros(2, np.float32), 'reset': True}
    obs = env.step(action)
    states = [{'state': env.state, 'info': env.info}]
    save_incomplete_attempt(tmp_path, [obs], [], states,
        {'episode': 0, 'track_id': 'rwanda_official_short'}, EvaluationStopped('signal'), env, action)
    result = json.loads((tmp_path / 'result.json').read_text())
    assert result['status'] == 'incomplete' and not result['valid_lap']
    assert result['steps'] == 0 and result['observations_recorded'] == 1
    assert result['actor_transitions_recorded'] == 0
    assert not (tmp_path / 'trajectory.npz').exists()
    with np.load(tmp_path / 'observations.npz', allow_pickle=False) as data:
        assert not data['is_last'][0] and not data['is_terminal'][0]
    assert json.loads((tmp_path / 'states.json').read_text()) == states


def test_incomplete_save_does_not_replace_a_completed_attempt(tmp_path):
    from corsa_learning.evaluate import save_incomplete_attempt
    previous = {'valid_lap': True, 'status': 'complete', 'episode': 0}
    (tmp_path / 'result.json').write_text(json.dumps(previous))
    save_incomplete_attempt(tmp_path, [], [], [], {}, RuntimeError('after completion'),
        SimpleNamespace(), {'action': [0, 0], 'reset': False})
    assert json.loads((tmp_path / 'result.json').read_text()) == previous
    assert (tmp_path / 'post_result_error.json').exists()

import base64
import copy
import json
import signal
import numpy as np
import pytest
from corsa_env.game import GameEnv, GAME_ENVIRONMENT, GAME_TRACK
from corsa_learning.collect import SteeringPerturbation, write_json
from corsa_learning.collect_game import (APP_COMMIT, PINNED_FILES, CONTROLLER_PATH, BRIDGE_PATH,
    REFERENCE_SOURCE, RECOVERY_SOURCE, canonical_hash, collect_episode,
    native_train_manifest, save_attempt, strict_reference_lap)
from corsa_learning.demonstrations import dataset_episodes, sha256


class NativeBridge:
    """Deterministic transport fixture; uses the real GameEnv validator."""
    def __init__(self, fail_step=False, fail_reset=False):
        self.index, self.episode, self.teacher_calls = 0, 0, 0
        self.fail_step, self.fail_reset = fail_step, fail_reset

    def request(self, method, **params):
        if method == 'teacher_action':
            self.teacher_calls += 1
            return {'action': [.1, .3], 'tick': self.index * 20,
                'advances_physics': False, 'privileged': True,
                'source': 'native_autopilot_recommendation_held_40ms'}
        if method == 'reset':
            if self.fail_reset:
                raise RuntimeError('injected reset failure')
            self.index, self.episode = 0, self.episode + 1
            self.seed, self.max_steps = params['seed'], params['max_steps']
            action = [0., 0.]
        else:
            if self.fail_step:
                raise RuntimeError('injected action failure')
            self.index += 1
            action = params['action']
        i, tick = self.index, self.index * 20
        fidelity = {'original_car_mesh_loaded': True, 'original_track_mesh_loaded': True,
            'procedural_fallback_visible': False, 'authored_track_children': 2,
            'racing_line_visible': False, 'actual_main_thread': True,
            'actual_car_id': 'lc26', 'actual_track_id': GAME_TRACK,
            'canvas_width': 1280, 'canvas_height': 720, 'pixel_ratio': 1,
            'configured_graphics': {'quality': 'high', 'autoQuality': False, 'renderScale': 1},
            'effective_graphics_plan': {'quality': 'high', 'renderScale': 1, 'reflections': True,
                'msaa': True, 'bloom': True, 'shadows': 'full'},
            'driving_setup': {'realism': 'full', 'fuelKg': 35}}
        fidelity['sky'] = {'physical_sky_exists': True, 'atmosphere_ready': True,
            'blue_noise_ready': True, 'physical_sky_showing': True, 'cloud_seed': 0}
        state = {'episode_id': self.episode, 'step_id': i, 'tick': tick, 'sim_time': i * .04,
            'speed_mps': 5 + i, 'yaw_rate': .1, 'requested_action': action}
        info = {'environment': GAME_ENVIRONMENT, 'vehicle': 'lc26', 'track_id': GAME_TRACK,
            'renderer': 'original_DriveSession_WebGL_postFX', 'camera': 'tv_pod',
            'ai_autopilot': False, 'auto_recovery_enabled': False,
            'native_ai_execution_enabled': False, 'human_input_enabled': False,
            'main_thread': True, 'physics_advances_only_on_step': True,
            'action_dt': .04, 'physics_dt': .002, 'fidelity': fidelity,
            'native_physics_ticks': tick, 'native_physics_time_ms': i * 40,
            'mode': 'native_reference', 'controller_kind': 'native_planner_reference',
            'teacher_enabled': True, 'teacher_recommendations_allowed': True,
            'requested_action_held_for_ticks': 20 if i else 0,
            'applied_controls_per_tick': [{'tick': tick - 19 + k, 'requested_action': action,
                'steer': action[0], 'throttle': action[1], 'brake': 0} for k in range(20)] if i else [],
            'reference_profile': {'speed_cap_mps': 25, 'pace_scale': .6},
            'initial_speed_mps': 5, 'max_steps': self.max_steps, 'seed': self.seed,
            'termination_reason': 'time_limit' if i == self.max_steps else None}
        frame = {key: state[key] for key in ('episode_id', 'step_id', 'tick')}
        frame.update(width=64, height=64, channels=3, dtype='uint8',
            resize='whole_native_canvas_bilinear',
            rgb_base64=base64.b64encode(np.full((64, 64, 3), i, np.uint8)).decode())
        return {'state': state, 'info': info, 'image': frame, 'reward': i * .1,
            'terminated': False, 'truncated': i == self.max_steps}

    def close(self):
        pass


def build_dataset(path, amplitude=.02):
    bridge = NativeBridge()
    env = GameEnv(seed=1000, max_steps=3, mode='native_reference', bridge=bridge)
    pulse = SteeringPerturbation(amplitude=amplitude, steps=1, interval=2, warmup=0, seed=1000)
    arrays, states, result = collect_episode(env, perturbation=pulse)
    source = RECOVERY_SOURCE if amplitude else REFERENCE_SOURCE
    manifest = {'schema_version': 2, 'environment': GAME_ENVIRONMENT, 'status': 'complete',
        'policy_source': source, 'learned_driver': False, 'privileged': True,
        'provenance': {'simulator_commit': APP_COMMIT}, 'tracks': {GAME_TRACK: native_train_manifest()},
        'profile': states[0]['info']['reference_profile'], 'actual_game_profile': env.profile,
        'actual_game_profile_sha256': canonical_hash(env.profile),
        'controller_sha256': PINNED_FILES[CONTROLLER_PATH], 'controller_helper_sha256': PINNED_FILES[BRIDGE_PATH],
        'action_dt_seconds': .04, 'physics_ticks_per_action': 20, 'physics_substeps_per_action': 80,
        'collection': {'episodes_requested': 1, 'random_start': False, 'image_size': 64,
            'initial_speed_mps': 5, 'reset_seed_method': 'native_full_reset_v1',
            'seed_changes_start_state': False, 'seed': 1000, 'max_episode_steps': 3,
            'steering_perturbation': pulse.profile()}, 'episodes': []}
    for folder in ('episodes', 'states'):
        (path / folder).mkdir(parents=True)
    save_attempt(path, manifest, arrays, states, result, 0)
    return env, bridge, arrays, states, manifest


def test_native_collection_alignment_masks_and_teacher_calls(tmp_path):
    env, bridge, arrays, states, manifest = build_dataset(tmp_path)
    assert bridge.teacher_calls == 3
    assert arrays['image'].shape == (4, 64, 64, 3)
    assert manifest['episodes'][0]['bc_excluded_action_indices'] == [0, 2]
    assert not manifest['episodes'][0]['valid_reference_lap']
    assert arrays['is_last'][-1] and not arrays['is_terminal'][-1]  # Timeout bootstraps.
    assert np.all(arrays['action'][-1] == 0)
    assert states[1]['reference_action'] == arrays['action'][1].tolist()
    loaded = list(dataset_episodes(tmp_path, env.obs_space))
    np.testing.assert_array_equal(loaded[0][1]['action'], arrays['action'])


def test_unperturbed_native_data_has_no_mask(tmp_path):
    env, bridge, arrays, states, manifest = build_dataset(tmp_path, amplitude=0)
    assert manifest['episodes'][0]['bc_excluded_action_indices'] == []
    assert len(list(dataset_episodes(tmp_path, env.obs_space))) == 1


def rewrite_states(path, manifest, states):
    entry = manifest['episodes'][0]
    write_json(path / entry['states_file'], states)
    entry['states_sha256'] = sha256(path / entry['states_file'])
    write_json(path / 'dataset.json', manifest)


@pytest.mark.parametrize('mutation', ['heldout', 'source', 'fallback', 'tick', 'reward', 'teacher',
    'mask', 'flag', 'pixels', 'fake_lap', 'profile', 'missing_applied', 'raw_action', 'missing_raw_info',
    'reset_metadata', 'false_learned_label'])
def test_native_import_rejects_corrupt_or_mislabelled_data(tmp_path, mutation):
    env, _, arrays, states, manifest = build_dataset(tmp_path)
    if mutation == 'heldout':
        manifest['episodes'][0]['track_id'] = 'spielberg_inner'
    elif mutation == 'source':
        manifest['provenance']['simulator_commit'] = 'f' * 40
    elif mutation == 'fallback':
        for info in (states[1]['info'], states[1]['transition']['info']):
            info['fidelity']['procedural_fallback_visible'] = True
    elif mutation == 'tick':
        states[1]['state']['tick'] += 1
    elif mutation == 'reward':
        states[1]['transition']['reward'] += 1
    elif mutation == 'teacher':
        states[0]['teacher_response']['tick'] = 20
    elif mutation == 'mask':
        states[0]['bc_target_valid'] = True
    elif mutation == 'flag':
        states[1]['transition']['terminated'] = True
    elif mutation == 'pixels':
        states[1]['image_sha256'] = '0' * 64
    elif mutation == 'fake_lap':
        manifest['episodes'][0]['valid_reference_lap'] = True
    elif mutation == 'profile':
        manifest['actual_game_profile']['camera'] = 'cockpit'
        manifest['actual_game_profile_sha256'] = canonical_hash(manifest['actual_game_profile'])
    elif mutation == 'missing_applied':
        for info in (states[1]['info'], states[1]['transition']['info']):
            info['applied_controls_per_tick'].pop()
    elif mutation == 'raw_action':
        states[1]['state']['requested_action'] = [1., 1.]
    elif mutation == 'missing_raw_info':
        states[1]['transition']['info'] = {}
    elif mutation == 'reset_metadata':
        manifest['episodes'][0]['source_metadata']['reset_seed'] += 1
    else:
        manifest['episodes'][0]['result']['learned_driver'] = True
    rewrite_states(tmp_path, manifest, states)
    with pytest.raises(ValueError):
        list(dataset_episodes(tmp_path, env.obs_space))


@pytest.mark.parametrize('reset', [False, True])
def test_failed_attempt_retains_raw_error_without_fake_transition(reset):
    bridge = NativeBridge(fail_step=not reset, fail_reset=reset)
    env = GameEnv(mode='native_reference', bridge=bridge)
    arrays, states, result = collect_episode(env)
    assert result['episode_complete'] is False and result['steps'] == 0
    assert result['valid_reference_lap'] is False
    assert 'injected' in result['failed_request']['error']
    if reset:
        assert arrays == {} and states == []
    else:
        assert len(states) == 1 and not arrays['is_last'][0]
        assert states[0]['reference_action'] is None
        assert result['failed_request']['attempted_action'] == np.array([.1, .3], np.float32).tolist()
        assert np.all(arrays['action'] == 0)


def test_native_lap_requires_consistent_sectors_and_no_contact():
    obs = {'is_last': True, 'is_terminal': True}
    info = {'environment': GAME_ENVIRONMENT, 'mode': 'native_reference',
        'controller_kind': 'native_planner_reference', 'teacher_enabled': True,
        'ai_autopilot': False, 'native_ai_execution_enabled': False,
        'termination_reason': 'lap_complete', 'lap_valid': True, 'lap_count': 1,
        'off_track_time_s': 0, 'wall_contact_time_s': 0,
        'native_last_lap_valid': True, 'native_lap_count': 2, 'native_lap_count_at_reset': 1,
        'native_last_lap_ms': 60000, 'native_sector_times_ms': [10000, 20000, 30000],
        'native_lap_summary': {'valid': True, 'autopilot': False, 'lapTimeMs': 60000,
            'sectorTimesMs': [10000, 20000, 30000]}}
    assert strict_reference_lap(obs, info)
    assert not strict_reference_lap(obs, {**info, 'off_track_time_s': .002})
    assert not strict_reference_lap(obs, {**info, 'native_sector_times_ms': [10000, 20000, 40000]})
    assert not strict_reference_lap(obs, {**info, 'native_lap_count': 3})


@pytest.mark.parametrize('failure', ['signal', 'close'])
def test_main_retains_attempt_and_final_status_on_shutdown(tmp_path, monkeypatch, failure):
    from corsa_learning import collect_game
    bridge = NativeBridge()
    original_request = bridge.request
    if failure == 'signal':
        def interrupted_request(method, **params):
            if method == 'step':
                signal.raise_signal(signal.SIGTERM)
            return original_request(method, **params)
        bridge.request = interrupted_request
    env = GameEnv(seed=1000, max_steps=1, mode='native_reference', bridge=bridge)
    if failure == 'close':
        def failed_close():
            raise RuntimeError('injected close failure')
        env.close = failed_close
    monkeypatch.setattr(collect_game, 'GameEnv', lambda **kwargs: env)
    monkeypatch.setattr(collect_game, 'source_provenance', lambda: {'simulator_commit': APP_COMMIT})
    with pytest.raises((SystemExit, RuntimeError)):
        collect_game.main(['--logdir', str(tmp_path), '--episodes', '1', '--max-episode-steps', '1'])
    manifest = json.loads((tmp_path / 'dataset.json').read_text())
    assert len(manifest['episodes']) == 1
    assert manifest['status'] == ('incomplete' if failure == 'signal' else 'complete')
    if failure == 'signal':
        assert 'signal' in manifest['episodes'][0]['result']['error']
        assert manifest['episodes'][0]['result']['failed_request']['attempted_action']
        with pytest.raises(ValueError):
            list(dataset_episodes(tmp_path, env.obs_space))


def test_stop_during_serialization_finishes_save_then_stops(tmp_path, monkeypatch):
    from corsa_learning import collect_game
    env = GameEnv(seed=1000, max_steps=1, mode='native_reference', bridge=NativeBridge())
    monkeypatch.setattr(collect_game, 'GameEnv', lambda **kwargs: env)
    monkeypatch.setattr(collect_game, 'source_provenance', lambda: {'simulator_commit': APP_COMMIT})
    original_save = np.savez_compressed
    def interrupted_save(*args, **kwargs):
        signal.raise_signal(signal.SIGTERM)
        return original_save(*args, **kwargs)
    monkeypatch.setattr(np, 'savez_compressed', interrupted_save)
    with pytest.raises(SystemExit, match='incomplete'):
        collect_game.main(['--logdir', str(tmp_path), '--episodes', '2', '--max-episode-steps', '1'])
    manifest = json.loads((tmp_path / 'dataset.json').read_text())
    assert manifest['status'] == 'incomplete'
    assert len(manifest['episodes']) == 1  # No second reset after the stop request.
    episode = manifest['episodes'][0]
    assert episode['result']['episode_complete']
    assert sha256(tmp_path / episode['file']) == episode['sha256']
    with np.load(tmp_path / episode['file'], allow_pickle=False) as archive:
        assert len(archive['image']) == 2

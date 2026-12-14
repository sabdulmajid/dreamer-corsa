"""Constructed fixtures check collection safety; live laps are separate evidence."""
import copy
import json
import numpy as np
import pytest
from corsa_env import ROOT
from corsa_env.game import GameEnv
from corsa_learning.centerline_teacher import CenterlineTeacher, CenterlineSettings, CONTROLLER_PATH
from corsa_learning.collect_game import collect_episode, save_attempt
from corsa_learning.demonstrations import dataset_episodes, sha256
from test_game_collection import NativeBridge, build_dataset


def native_pose(controller, distance=500.):
    position, tangent, _ = controller.sample(distance)
    yaw = np.arctan2(tangent[0], tangent[2])
    return dict(position=position.tolist(), quaternion=[0., float(np.sin(yaw / 2)), 0., float(np.cos(yaw / 2))],
        speed_mps=20., yaw_rate=0., tick=0), dict(track_id='rwanda_official_short', track_split='train',
        mode='native_reference', track_s_m=distance, lateral_offset_m=0.)


def test_centerline_uses_center_samples_and_rejects_other_scope():
    controller = CenterlineTeacher()
    assert np.array_equal(controller.sample(0)[0], controller.positions[0])
    assert np.array_equal(controller.sample(controller.length)[0], controller.sample(0)[0])
    state, info = native_pose(controller)
    action, diagnostic = controller.control(state, info)
    assert np.isfinite(action).all() and np.all(np.abs(action) <= 1)
    assert diagnostic['target_lateral_m'] == 0
    for change in ({'track_id': 'spielberg_inner'}, {'track_split': 'test'}, {'mode': 'agent'}):
        with pytest.raises(ValueError, match='RISE TRAIN'):
            controller.control(state, {**info, **change})


def test_lateral_pulse_is_bounded_alternates_and_returns_to_center():
    controller = CenterlineTeacher(CenterlineSettings(lateral_pulse_m=1.25))
    cfg = controller.settings
    values = [controller.lateral_target(i, 0) for i in range(1000)]
    assert all(value == 0 for value in values[:cfg.pulse_warmup])
    assert .5 < max(values) <= 1.25 and -1.25 <= min(values) < -.5
    assert values[cfg.pulse_warmup + cfg.pulse_steps] == 0
    assert controller.lateral_target(cfg.pulse_warmup + 50, 1) == -controller.lateral_target(cfg.pulse_warmup + 50, 0)


def centerline_dataset(path):
    _, _, _, _, manifest = build_dataset(path, amplitude=0)
    controller = CenterlineTeacher(CenterlineSettings(lateral_pulse_m=1.25, pulse_warmup=0,
        pulse_steps=1, pulse_interval=2))
    bridge = NativeBridge()
    request = bridge.request
    def with_pose(method, **params):
        result = request(method, **params)
        if method in ('reset', 'step'):
            pose, road = native_pose(controller, 500 + bridge.index)
            result['state'].update(position=pose['position'], quaternion=pose['quaternion'])
            result['info'].update(track_s_m=road['track_s_m'], lateral_offset_m=0.)
        return result
    bridge.request = with_pose
    env = GameEnv(seed=1000, max_steps=3, mode='native_reference', bridge=bridge)
    arrays, states, result = collect_episode(env, controller=controller)
    manifest.update(policy_source=controller.policy_source, episodes=[],
        centerline_controller_profile=controller.profile(), controller_source_path=CONTROLLER_PATH,
        controller_sha256=sha256(ROOT / CONTROLLER_PATH))
    save_attempt(path, manifest, arrays, states, result, 0)
    return env, bridge, arrays, states, manifest


def test_centerline_collection_never_calls_native_teacher_and_preserves_targets(tmp_path):
    env, bridge, arrays, states, manifest = centerline_dataset(tmp_path)
    assert bridge.teacher_calls == 0
    assert manifest['episodes'][0]['bc_excluded_action_indices'] == [0, 2]
    assert states[-1]['teacher_response'] is None and not states[-1]['bc_target_valid']
    assert np.array_equal(arrays['action'][1], states[2]['state']['requested_action'])
    checked = list(dataset_episodes(tmp_path, env.obs_space))
    assert len(checked) == 1 and len(checked[0][1]['image']) == 4


@pytest.mark.parametrize('change', ['native_teacher', 'target', 'mask', 'track',
                                  'diagnostic', 'action_ulp', 'delta', 'header_type'])
def test_centerline_validation_rejects_changed_teacher_or_targets(tmp_path, change):
    env, _, _, states, manifest = centerline_dataset(tmp_path)
    if change == 'native_teacher':
        states[0]['teacher_response']['native_teacher_called'] = True
    elif change == 'target':
        states[0]['reference_action'][0] += .1
    elif change == 'mask':
        states[0]['bc_target_valid'] = True
    elif change == 'track':
        states[0]['info']['track_split'] = 'test'
    elif change == 'diagnostic':
        states[0]['teacher_response']['diagnostic']['curvature_left'] += 1e-5
    elif change == 'action_ulp':
        value = float(np.nextafter(np.float32(states[0]['reference_action'][0]), np.float32(np.inf)))
        states[0]['reference_action'][0] = value
        states[0]['teacher_response']['action'][0] = value
    elif change == 'delta':
        states[0]['steering_perturbation'] += 1e-12
    else:
        states[0]['teacher_response']['privileged'] = 1
    entry = manifest['episodes'][0]
    state_path = tmp_path / entry['states_file']
    state_path.write_text(json.dumps(states))
    entry['states_sha256'] = sha256(state_path)
    (tmp_path / 'dataset.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        list(dataset_episodes(tmp_path, env.obs_space))


def test_centerline_allows_only_float64_diagnostic_roundoff(tmp_path):
    env, _, _, states, manifest = centerline_dataset(tmp_path)
    for field in ('diagnostic', 'centerline_diagnostic'):
        value = states[0]['teacher_response'][field]['curvature_left']
        states[0]['teacher_response'][field]['curvature_left'] = float(np.nextafter(value, np.inf))
    entry = manifest['episodes'][0]
    state_path = tmp_path / entry['states_file']
    state_path.write_text(json.dumps(states))
    entry['states_sha256'] = sha256(state_path)
    (tmp_path / 'dataset.json').write_text(json.dumps(manifest))
    assert len(list(dataset_episodes(tmp_path, env.obs_space))) == 1

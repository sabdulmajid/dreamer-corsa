import base64
import numpy as np
import pytest
from corsa_env.env import CorsaEnv
from corsa_env.transport import Renderer


def test_reset_action_reward_and_truncation():
    env = CorsaEnv(backend='mock', max_steps=2)
    reset = env.step({'action': [0, 1], 'reset': True})
    assert reset['is_first'] and not reset['is_last']
    assert reset['reward'] == 0
    assert reset['image'].shape == (64, 64, 3)
    assert reset['image'].dtype == np.uint8
    first = env.step({'action': [0.25, 1], 'reset': False})
    assert not first['is_first'] and not first['is_last']
    assert first['reward'] > 0
    np.testing.assert_allclose(first['proprio'], [.1, .25])
    assert env.state['tick'] == 20
    assert env.state['sim_time'] == .04
    last = env.step({'action': [0, 0], 'reset': False})
    assert last['is_last'] and not last['is_terminal']
    again = env.step({'action': [0, 0], 'reset': False})
    assert again['is_first'] and again['reward'] == 0


@pytest.mark.parametrize('action', [[float('nan'), 0], [0], [[0, 0]]])
def test_invalid_action_rejected(action):
    with pytest.raises(ValueError):
        CorsaEnv(backend='mock').step({'action': action, 'reset': True})


def test_sensor_rejects_stale_frame():
    renderer = object.__new__(Renderer)
    renderer.request = lambda *a: {'ok': True, 'tick': 20, 'step_id': 0}
    with pytest.raises(RuntimeError, match='Stale'):
        renderer.frame('test', {'tick': 20, 'step_id': 1}, 64)


def test_sensor_shape_and_bytes():
    renderer = object.__new__(Renderer)
    renderer.request = lambda *a: {'ok': True, 'tick': 20, 'step_id': 1,
        'width': 64, 'height': 64, 'channels': 3, 'dtype': 'uint8',
        'rgb_base64': base64.b64encode(bytes(64 * 64 * 3)).decode()}
    frame = renderer.frame('test', {'tick': 20, 'step_id': 1}, 64)
    assert frame.shape == (64, 64, 3)
    assert frame.dtype == np.uint8


def test_policy_has_no_privileged_inputs():
    env = CorsaEnv(backend='mock')
    assert set(env.obs_space) == {'image', 'proprio', 'reward', 'is_first', 'is_last', 'is_terminal'}
    assert set(env.act_space) == {'action', 'reset'}


def test_lap_requires_valid_route_and_external_controller():
    from corsa_learning.evaluate import valid_lap
    info = {'lap_count': 1, 'lap_valid': True, 'termination_reason': 'lap_complete',
            'completed_checkpoints': 16, 'mode': 'agent', 'controller_kind': 'external_agent'}
    assert valid_lap(info)
    for key, value in [('lap_valid', False), ('completed_checkpoints', 15),
                       ('mode', 'teacher'), ('controller_kind', 'librecorsa_builtin_reference'),
                       ('termination_reason', 'time_limit')]:
        assert not valid_lap({**info, key: value})


def test_checkpoint_digest_rejects_missing_model(tmp_path):
    from corsa_learning.evaluate import checkpoint_digest
    with pytest.raises(FileNotFoundError):
        checkpoint_digest(tmp_path)


def test_remote_source_manifest_rejects_dirty_or_unpinned_source(tmp_path, monkeypatch):
    import json
    from corsa_learning.common import source_provenance, UPSTREAM_SHA
    path = tmp_path / 'source.json'
    manifest = {'schema_version': 1, 'project_commit': 'a' * 40,
        'simulator_commit': 'b' * 40, 'dreamer_commit': UPSTREAM_SHA,
        'project_has_uncommitted_changes': False}
    path.write_text(json.dumps(manifest))
    monkeypatch.setenv('DC_SOURCE_STATE_FILE', str(path))
    assert source_provenance()['source_kind'] == 'staged_snapshot'
    path.write_text(json.dumps({**manifest, 'project_has_uncommitted_changes': True}))
    with pytest.raises(ValueError, match='clean commit'):
        source_provenance()
    path.write_text(json.dumps({**manifest, 'dreamer_commit': 'c' * 40}))
    with pytest.raises(ValueError, match='pinned Dreamer'):
        source_provenance()


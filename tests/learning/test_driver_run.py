"""Check the release entry points without downloading weights or opening a browser."""
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import requests

from scripts.driver import run, setup


def test_reject_edited_game_even_at_pinned_commit(tmp_path, monkeypatch):
    (tmp_path / '.git').touch()
    monkeypatch.setattr(setup, 'APP', tmp_path)
    git = Mock(side_effect=[setup.GAME_REV, ' M src/engine.ts\n'])
    monkeypatch.setattr(setup.subprocess, 'check_output', git)
    with pytest.raises(SystemExit, match='local edits'):
        setup.check_game()


def download(monkeypatch, data):
    response = Mock()
    response.iter_content.return_value = [data[:2], data[2:]]
    request = Mock()
    request.return_value.__enter__ = Mock(return_value=response)
    request.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(requests, 'get', request)
    return request


def test_cache_is_verified_on_every_use(monkeypatch, tmp_path):
    data = b'fixture'
    request = download(monkeypatch, data)
    path = tmp_path / 'cache' / 'driver.npz'
    expected = hashlib.sha256(data).hexdigest()
    for _ in range(2):
        run.fetch(path, expected=expected)
    assert path.read_bytes() == data
    path.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='Unexpected file'):
        run.fetch(path, expected=expected)
    assert path.read_bytes() == b'corrupt'
    request.assert_called_once()


@pytest.mark.parametrize('max_bytes', [2, 200])
def test_incomplete_or_large_download_never_installed(monkeypatch, tmp_path, max_bytes):
    download(monkeypatch, b'bad content')
    with pytest.raises(ValueError):
        run.fetch(tmp_path / 'driver.npz', max_bytes=max_bytes)
    assert not list(tmp_path.iterdir())


def test_timing_excludes_compile_and_counts_misses():
    assert run.latency([300]) is None
    stats = run.latency([300, 1, 40, 55])
    assert stats == dict(samples=3, median_ms=40., p95_ms=53.5, over_40_ms=1)


def test_no_actions_sent_after_termination(tmp_path):
    def step(action):
        assert action['reset'] == (env.state['step_id'] == -1)
        i = env.state['step_id'] + 1
        env.state.update(step_id=i, tick=20*i, sim_time=.04*i)
        return dict(image=np.full((64, 64, 3), i, np.uint8), proprio=np.array([10., 0.]),
                    is_terminal=np.bool_(False), is_last=np.bool_(i == 25))
    env = SimpleNamespace(step=step, state={'step_id': -1}, info=dict(
        fidelity={'webgl_renderer': 'unit test'}, wall_contact_time_s=0,
        off_track_time_s=0, termination_reason='time_limit'))
    policy = Mock(return_value=(None, {'action': np.array([[.25, -.75]])}, None))
    summary = run.drive(env, policy, None, tmp_path)
    assert policy.call_count == summary['actions'] == 25
    assert summary['ticks'] == 500 and summary['lap_ms'] is None
    assert not summary['clean_lap']
    commands = [json.loads(row) for row in (tmp_path / 'controls.jsonl').read_text().splitlines()]
    assert len(commands) == 25 and commands[0]['pedal'] == -.75


def test_forecast_window_uses_the_frame_before_each_command(tmp_path):
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    env = SimpleNamespace(state={'step_id': -1}, info=dict(
        fidelity={'webgl_renderer': 'test'}, wall_contact_time_s=0,
        off_track_time_s=0, termination_reason='time_limit'))

    def step(action):
        index = env.state['step_id'] + 1
        env.state.update(step_id=index, tick=20*index, sim_time=index*.04)
        image.fill(index)
        return dict(image=image, proprio=np.array([index, 0.], np.float32),
                    is_terminal=np.bool_(False), is_last=np.bool_(index == 70))

    def policy(carry, obs):
        return carry, dict(action=obs['proprio'] / 100), None

    env.step = step
    samples = []
    run.drive(env, policy, None, tmp_path, forecast_start=3, samples=samples)
    assert len(samples) == 64
    for index, sample in enumerate(samples, start=3):
        assert set(sample) == {'image', 'proprio', 'action'}
        assert (sample['image'] == index).all()
        assert sample['proprio'][0] == index
        assert sample['action'][0] == pytest.approx(index / 100)


@pytest.mark.parametrize('name,baseline,scale,cruise', [
    ('adaptive', False, 1., 29.85),
    ('adaptive-fast', True, 1.08, 31.85),
])
def test_adaptive_driver_uses_the_declared_camera_and_cruise(
        name, baseline, scale, cruise, monkeypatch, tmp_path):
    from scripts.guidance8 import camera
    kernel = np.arange(32, dtype=np.float32).reshape(16, 2)
    policy = SimpleNamespace(adapter={'camera': {'w2': kernel.copy()}})
    agent = Mock()
    load = Mock(return_value=policy)
    monkeypatch.setattr(run, 'configuration', lambda cfg: cfg)
    monkeypatch.setattr(run, 'agent_for', lambda cfg, env: agent)
    monkeypatch.setattr(run, 'load_policy', load)
    monkeypatch.setattr(camera, 'apply_calibration',
                        lambda p, data: setattr(p, 'cruise', data['cruise']))
    args = SimpleNamespace(driver=name, weights=tmp_path / 'test', seed=1)
    wrapper, _ = run.load_driver(None, args, tmp_path)
    load.assert_called_once_with(agent, args.weights, baseline=baseline)
    assert wrapper.boundaries.cruise == cruise
    assert not hasattr(wrapper.camera, 'cruise')
    actual = np.asarray(wrapper.camera.adapter['camera']['w2'])
    np.testing.assert_array_equal(actual[:, 0], kernel[:, 0])
    np.testing.assert_array_equal(actual[:, 1], kernel[:, 1] * scale)

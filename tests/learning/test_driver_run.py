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

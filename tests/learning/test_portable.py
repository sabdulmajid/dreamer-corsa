"""The downloadable demo must never unpickle a file or silently change the actor."""
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from corsa_learning import portable
from scripts.driver import export_weights


def test_sources_match_published_speed_study():
    root = Path(__file__).resolve().parents[2]
    study = json.loads((root / 'evidence/speed/calibration.json').read_text())
    assert study['checkpoint_sha256'] == portable.SOURCE_SHA256
    assert study['source_checkpoint'] == portable.BASELINE_SHA256


def test_road_coefficients_match_frozen_test():
    folder = Path(__file__).resolve().parents[2] / 'evidence' / 'transfer'
    freeze = json.loads((folder / 'freeze.json').read_text())
    data = (folder / 'calibration.json').read_bytes()
    assert hashlib.sha256(data).hexdigest() == freeze['calibration_sha256']
    assert json.loads(data)['training'] == freeze['train_data_sha256']
    assert freeze['checkpoint']['checkpoint_sha256'] == portable.BASELINE_SHA256


def test_reject_unverified_bytes_before_parsing(tmp_path, monkeypatch):
    path = tmp_path / 'untrusted'
    path.write_bytes(b'not the expected checkpoint')
    monkeypatch.setattr(np, 'load', Mock(side_effect=AssertionError('unexpected NPZ parsing')))
    monkeypatch.setattr(export_weights.pickle, 'loads', Mock(side_effect=AssertionError('unpickling')))
    with pytest.raises(ValueError, match='SHA-256'):
        portable.load_policy(None, path)
    with pytest.raises(ValueError, match='Unrecognized'):
        export_weights.export_weights(path, path, tmp_path / 'out.npz')


def fixture_agent():
    kernel = 'pol/mlp/linear0/kernel'
    agent = Mock(policy_keys=[kernel], policy_params={kernel: np.zeros((640, 64), np.float32)})
    arrays = {f'camera/{k}': v for k, v in portable.camera_init(4).items()}
    arrays['baseline/w2'] = arrays['camera/w2'].copy()
    arrays['camera/w2'][:, 1] *= 1.04
    arrays['projection'] = np.ones((6, 640), np.float32)
    arrays[kernel] = np.ones((640, 64), np.float32)
    return agent, arrays


def archive(tmp_path, monkeypatch, arrays):
    path = tmp_path / 'fixture.npz'
    np.savez(path, **arrays)
    monkeypatch.setattr(portable, 'WEIGHTS_SHA256', hashlib.sha256(path.read_bytes()).hexdigest())
    return path


@pytest.mark.parametrize('baseline', (False, True))
def test_only_the_camera_matrix_changes(tmp_path, monkeypatch, baseline):
    agent, arrays = fixture_agent()
    path = archive(tmp_path, monkeypatch, arrays)
    readout = Mock()
    monkeypatch.setattr(portable, 'PolicyReadout', readout)
    policy = portable.load_policy(agent, path, baseline=baseline)
    assert policy is readout.return_value
    model, mode, adapter = readout.call_args.args
    assert model is agent and mode == 'mean'
    np.testing.assert_array_equal(adapter['camera']['w2'],
                                  arrays['baseline/w2' if baseline else 'camera/w2'])
    restored, = agent.load.call_args.args
    assert restored['counters']['actions'] == 0
    assert sorted(restored['params']) == agent.policy_keys


@pytest.mark.parametrize('fault', ('extra', 'missing', 'shape', 'object', 'nonfinite'))
def test_invalid_arrays_never_reach_agent(tmp_path, monkeypatch, fault):
    agent, arrays = fixture_agent()
    if fault == 'extra':
        arrays['metadata'] = np.array(1.)
    if fault == 'missing':
        del arrays['baseline/w2']
    if fault == 'shape':
        arrays[agent.policy_keys[0]] = np.ones((1,), np.float32)
    if fault == 'object':
        arrays['projection'] = np.array([None])
    if fault == 'nonfinite':
        arrays['camera/w0'][0, 0] = np.nan
    with pytest.raises(ValueError):
        portable.load_policy(agent, archive(tmp_path, monkeypatch, arrays))
    agent.load.assert_not_called()

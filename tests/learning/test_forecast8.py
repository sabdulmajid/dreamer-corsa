"""No trained checkpoint or GPU is required to check forecast alignment."""
import numpy as np
import pytest

from scripts.forecast8.run import drift_features, errors, measure
from scripts.forecast8.verify import read, verify
from scripts.limit.motion import design, rollout


def test_drift_is_causal_and_preserves_first_step():
    rng = np.random.default_rng(2)
    context = rng.normal(size=(3, 32, 2))
    prior = rng.normal(size=context.shape)
    commands = rng.normal(size=context.shape)
    width = design(context, context, commands, prior).shape[-1]
    w = rng.normal(scale=.01, size=(width, 2))
    q = rng.normal(scale=.002, size=(2*width, 2))

    def predict():
        base = rollout(w, context, prior, commands)
        corrected = base + drift_features(context, prior, commands, base) @ q
        np.testing.assert_array_equal(corrected[:, 0], base[:, 0])
        return corrected

    before = predict()
    commands[:, 12:, 1] += 1
    after = predict()
    np.testing.assert_array_equal(before[:, :12], after[:, :12])
    assert not np.array_equal(before[:, 12:], after[:, 12:])


def test_blind_forecasts_and_command_alignment(tmp_path):
    # Future measurements are non-zero. Only the scoring code may see them.
    data = dict(image=np.zeros((65, 2, 2, 3), np.uint8), proprio=np.zeros((65, 2)),
                action=np.arange(128).reshape(64, 2))
    data['image'][32:] = 255
    data['proprio'][32:] = [5., -.25]

    def inspect(obs, prev, cmds, seed):
        assert not obs['image'].any() and not obs['proprio'].any()
        np.testing.assert_array_equal(prev[0, 1:], data['action'][:31])
        np.testing.assert_array_equal(cmds[0], data['action'][31:63])
        return obs

    def imagine(*args):
        inspect(*args)
        return np.zeros((1, 32, 2))

    result = measure(data, inspect, imagine, np.zeros((30, 2)), np.zeros((56, 2)),
                     tmp_path/'metrics.npz')
    assert result['windows'] == result['discarded'] == 1
    for key, curve in result['per_step_mae'].items():
        assert curve['speed_kmh'] == [18.]*32
        assert curve['yaw_rad_s'] == [.25]*32
        if key in ('native', 'repeat'):
            assert curve['rgb_255'] == [255.]*32
        else:
            assert 'rgb_255' not in curve


def test_error_units_and_horizon_index():
    truth = {'proprio': np.zeros((2, 32, 2))}
    pred = {'proprio': np.zeros((2, 32, 2))}
    pred['proprio'][1, -1] = [-10., .2]
    row = errors(truth, pred)
    assert row['speed_kmh'][-1] == 18. and row['yaw_rad_s'][-1] == .1
    assert not row['speed_kmh'][:-1].any()


def test_verify_rejects_split_overlap_and_incomplete_predictions():
    report = read('evidence/forecast8/results.json')
    verify(report)
    probe = report['recordings']['motion01']
    expected = probe['sha256']
    probe['sha256'] = report['fit_archives'][0]
    with pytest.raises(ValueError, match='recording'):
        verify(report)
    probe['sha256'] = expected
    probe['per_step_mae']['native']['speed_kmh'].pop()
    with pytest.raises(ValueError, match='curve'):
        verify(report)


def test_follow_up_rejects_missing_branch_and_invalid_replay():
    from scripts.forecast8.verify import verify_response

    prior = read('evidence/forecast8/results.json')
    report = read('evidence/forecast8/response.json')
    verify_response(report, prior)
    branches = report['branches']
    branches['max_speed_error_mps'] = 1e-5
    with pytest.raises(ValueError, match='Physics replay'):
        verify_response(report, prior)
    branches['max_speed_error_mps'] = 0
    branches['speed_effects_kmh'].pop()
    with pytest.raises(ValueError, match='Missing pulse'):
        verify_response(report, prior)


def test_paired_branches_keep_steering_and_share_previous_observations():
    from scripts.forecast8.response import ORIGINS, PULSES, branch_arrays

    n = max(ORIGINS)+33
    data = dict(image=np.arange(n), proprio=np.zeros((n, 2)),
                action=np.zeros((n-1, 2), np.float32))
    rows = []
    for start in ORIGINS:
        for offset in PULSES:
            cmds = np.zeros((32, 2), np.float32)
            cmds[:8, 1] = offset
            rows.append(dict(origin=start, offset=offset, commands=cmds,
                             maxSpeed=0, maxYaw=0, motion=np.zeros_like(cmds)))
    sha = read('evidence/speed/higher-target/audit.json')['episodes'][0]['files_sha256']['states.json']
    record = dict(sha=sha, horizon=32, pulse=8, results=rows)
    obs, prev, commands, _ = branch_arrays(data, record)
    np.testing.assert_array_equal(obs['image'][:, -1], ORIGINS)
    assert not prev.any() and not commands[:, :, 8:].any()
    rows[1]['commands'][0, 0] = .1
    with pytest.raises(AssertionError):
        branch_arrays(data, record)

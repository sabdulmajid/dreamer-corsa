"""Verify temporal alignment and sensor boundaries with small constructed examples."""
import hashlib

import numpy as np
import pytest

from scripts.pace.prepare_motion import TRACK, align, prepare


def fixture():
    rows, frames = [], []
    images = np.stack([np.full((64, 64, 3), i, np.uint8) for i in range(3)])
    actions = [[.25, .9], [-.25, -.8]]
    for i in range(3):
        state = dict(step_id=i, tick=20*i, sim_time=i*.04, episode_id=7,
                     speed_mps=20+i, yaw_rate=i*.5, position=[7, 8, 9],
                     requested_action=actions[i-1] if i else [0., 0.])
        ticks = [dict(tick=20*(i-1)+j+1, requested_action=actions[i-1],
                      steer=j/20, throttle=.6 if i == 1 else 0.,
                      brake=.7 if i == 2 else 0., ignitionCut=1.) for j in range(20)] if i else []
        info = dict(track_split='train', track_id=TRACK, mode='agent', teacher_enabled=False,
                    applied_controls_per_tick=ticks, track_s_m=100+i)
        output = dict(action=actions[i], targetV=70.) if i < 2 else None
        rows.append(dict(state=state, info=info, output=output))
        frames.append(dict(frame_index=i, episode_id=7, step_id=i, tick=20*i, sim_time=i*.04,
                           policy_rgb_sha256=hashlib.sha256(images[i].tobytes()).hexdigest()))
    return rows, frames, images


def test_output_uses_only_current_observations_and_preserves_terminal():
    arrays = align(*fixture())
    assert set(arrays) == {'image', 'proprio', 'action', 'applied', 'is_first', 'is_terminal'}
    assert arrays['image'].dtype == np.uint8
    np.testing.assert_array_equal(arrays['image'][:, 0, 0, 0], [0, 1, 2])
    np.testing.assert_allclose(arrays['proprio'], [[20, 0], [21, .5], [22, 1]])
    np.testing.assert_array_equal(arrays['is_first'], [True, False, False])
    np.testing.assert_array_equal(arrays['is_terminal'], [False, False, True])
    np.testing.assert_allclose(arrays['action'], [[.25, .9], [-.25, -.8]])
    assert arrays['applied'].shape == (2, 20, 4)
    np.testing.assert_allclose(arrays['applied'][0, 19], [.95, .6, 0., 1.])
    np.testing.assert_allclose(arrays['applied'][1, 0], [0., 0., .7, 1.])


@pytest.mark.parametrize('change', [
    lambda r, f, x: r[0]['output'].update(action=[.1, .2]),
    lambda r, f, x: r[1]['info']['applied_controls_per_tick'][8].update(tick=5),
    lambda r, f, x: r[1]['info']['applied_controls_per_tick'].pop(),
    lambda r, f, x: r[1]['info']['applied_controls_per_tick'][4].update(brake=float('nan')),
    lambda r, f, x: r[1]['info'].update(teacher_enabled=True),
    lambda r, f, x: r[1]['info'].update(track_split='test'),
    lambda r, f, x: r[2].update(output=dict(action=[0, 0])),
    lambda r, f, x: x[1].fill(255),
    lambda r, f, x: f.reverse(),
])
def test_bad_examples_cannot_enter_export(change):
    args = fixture()
    change(*args)
    with pytest.raises(ValueError):
        align(*args)


def test_existing_dataset_is_never_overwritten(tmp_path):
    with pytest.raises(FileExistsError):
        prepare(tmp_path, tmp_path)


def test_fresh_mode_replays_each_drive_and_distrusts_adjacent_audit(tmp_path, monkeypatch):
    from scripts.pace import prepare_motion
    (tmp_path / 'race01-audit.json').write_text('{"native_valid_lap": true}')
    calls = []

    def reject_run(folder, require_lap):
        calls.append((folder, require_lap))
        raise ValueError('Motion replay failed')

    monkeypatch.setattr(prepare_motion, 'audit_motion', reject_run)
    with pytest.raises(ValueError, match='Motion replay failed'):
        prepare_motion.verified_audit(tmp_path / 'race01', fresh=True)
    assert calls == [(tmp_path / 'race01', True)]
    pinned, digest = prepare_motion.verified_audit(tmp_path / 'race01', fresh=False)
    assert pinned['kind'] == 'rise_motion_audit_v1' and len(digest) == 64
    assert len(calls) == 1


def test_fresh_audit_digest_has_same_encoding_as_audit_cli(tmp_path, monkeypatch):
    from scripts.pace import prepare_motion
    monkeypatch.setattr(prepare_motion, 'audit_motion',
                        lambda folder, require_lap: dict(verified=require_lap))
    report, digest = prepare_motion.verified_audit(tmp_path / 'race02', fresh=True)
    assert report['verified'] is True
    assert digest == hashlib.sha256(b'{\n  "verified": true\n}\n').hexdigest()

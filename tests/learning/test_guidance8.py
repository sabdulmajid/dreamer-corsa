"""Check confidence routing without a game, checkpoint or track metadata."""
import numpy as np
import pytest

from scripts.guidance8 import camera


def road():
    images = np.full((1, 64, 64, 3), 110, np.uint8)
    for row, half in enumerate((7, 10, 13), start=20):
        images[:, row, :32-half] = [85, 130, 70]
        images[:, row, 32+half:] = [85, 130, 70]
    return images


def test_road_requires_grass_outside_and_asphalt_inside():
    images = road()
    assert camera.support(images)[0] == 1
    images[:, :20] = 255
    images[:, 23:] = 0
    assert camera.support(images)[0] == 1
    images[:, 20:23] = [85, 130, 70]
    assert camera.support(images)[0] == 0
    images[:] = 110
    assert camera.support(images)[0] == 0


def test_gate_can_enter_and_leave_guidance_but_ignores_short_glitches():
    gate = camera.EdgeGate()
    assert not gate.update(.5)
    assert not gate.update(1.)
    for _ in range(100):
        gate.update(1.)
    assert gate.edges and gate.update(0.)
    for _ in range(100):
        gate.update(0.)
    assert not gate.edges and gate.switches == 2
    with pytest.raises(ValueError):
        gate.update(np.nan)


def test_one_stream_resets_on_first_without_track_information(monkeypatch):
    class Policy:
        label = 'camera'

        def __call__(self, carry, obs):
            return self.label, carry

    monkeypatch.setattr(camera, 'apply_calibration',
                        lambda policy, calibration: setattr(policy, 'label', 'edges'))
    policy = camera.GuidedPolicy(Policy(), {})
    obs = dict(image=road(), is_first=np.array([True]))
    carry = object()
    assert policy(carry, obs) == ('edges', carry)
    obs['is_first'][0] = False
    obs['image'][:] = 100
    assert policy(carry, obs) == ('edges', carry)
    obs['is_first'][0] = True
    assert policy(carry, obs) == ('camera', carry)
    assert policy.stats() == dict(camera_frames=1, edge_frames=0, switches=0)
    with pytest.raises(ValueError):
        policy(carry, dict(image=road(), is_first=np.array([True, True])))


def test_all_five_camera_trials_have_matching_timing_and_guidance():
    import hashlib
    import json
    from scripts.guidance8.verify import HERE, read, verify

    study = read(HERE / 'results.json')
    assert verify(study) == (5, 12726)
    trial = study['attempts']['arc-park']
    trial['result']['guidance']['edge_frames'] -= 1
    # Even a matching file digest must fail if the terminal observation is missing.
    data = (json.dumps(trial['result'], indent=2) + '\n').encode()
    trial['result_sha256'] = hashlib.sha256(data).hexdigest()
    with pytest.raises(ValueError, match='Camera count'):
        verify(study)
    del study['attempts']['arc-park']
    with pytest.raises(ValueError, match='missing trial'):
        verify(study)


def test_faster_repeat_checks_both_plans_and_original_game_times():
    from scripts.guidance8.verify import HERE, read, verify

    original = read(HERE / 'results.json')
    repeat = read(HERE / 'fast/results.json')
    assert verify(repeat, fast=True) == (5, 12101)
    deltas = []
    for road, attempt in repeat['attempts'].items():
        key = 'lap_ms' if road == 'rise' else 'native_lap_ms'
        time = attempt['result'][key]
        deltas.append(original['attempts'][road]['result'][key] - time if time else None)
    assert deltas == [512, 6018, 5248, 6118, 6324]
    with pytest.raises(ValueError, match='Different protocol'):
        verify(original, fast=True)
    repeat['attempts']['rise'] = original['attempts']['rise']
    with pytest.raises(ValueError, match='Incorrect driver'):
        verify(repeat, fast=True)

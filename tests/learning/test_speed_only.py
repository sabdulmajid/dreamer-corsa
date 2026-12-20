import jax
import numpy as np
import pytest

from corsa_learning import visual_actor
from scripts.controls.speed_only import ROADS, replace_speed, speed_only
from scripts.transfer6.camera import estimate
from scripts.transfer6.fit import DATA


@pytest.fixture(autouse=True)
def local_arrays():
    # Other Dreamer tests enable a global host-transfer guard. These unit tests
    # use tiny NumPy inputs and compare outputs on the host.
    with jax.transfer_guard("allow"):
        yield


def test_target_matches_road_edges_for_same_curve(monkeypatch):
    curves = np.array([-4., -1., 0., .25, 4.], dtype=np.float32)
    seen = np.stack([curves, np.full_like(curves, 50.)], axis=1)
    monkeypatch.setattr('scripts.transfer6.camera.centers', lambda _: curves[:, None])
    for cruise in [28., 35.]:
        expected = estimate(None, dict(gains=[1.], cruise=cruise))
        out = np.asarray(replace_speed(seen, cruise))
        np.testing.assert_array_equal(out[:, 0], curves)
        np.testing.assert_allclose(out[:, 1], expected[:, 1], atol=2e-6)


def test_original_camera_and_training_guard():
    assert set(ROADS.values()) == set(DATA)
    original = visual_actor.camera
    weights = visual_actor.camera_init(7)
    images = np.random.default_rng(3).integers(0, 256, (2, 64, 64, 3), dtype=np.uint8)
    baseline = original(weights, images)
    with pytest.raises(RuntimeError), speed_only(29.):
        out = visual_actor.camera(weights, images)
        np.testing.assert_array_equal(out[:, 0], baseline[:, 0])
        assert np.all((out[:, 1] >= 1) & (out[:, 1] <= 9))
        raise RuntimeError('Check restoration on failure')
    assert visual_actor.camera is original


def test_training_control_identity_and_replay():
    from corsa_learning.transfer import digest, read
    from scripts.controls.speed_only import BASE

    folder = BASE.parents[1] / 'controls'
    reference = read(BASE)
    protocol = read(folder / 'protocol.json')
    assert protocol['base_protocol_sha256'] == digest(BASE)
    assert protocol['checkpoint'] == reference['checkpoint']
    assert protocol['roads'] == ROADS
    for key in ('inputs', 'initial_speed_mps', 'max_actions', 'policy_seed',
                'environment_seed', 'action_readout'):
        assert protocol[key] == reference[key]
    for road, track in ROADS.items():
        audit = read(folder / f'{road}-audit.json')
        calibrated = read(BASE.parent / f'{road}-audit.json')
        replay = folder / f'{road}-replay.json'
        assert audit['track_id'] == track
        assert audit['frozen_protocol_sha256'] == digest(folder / 'protocol.json')
        assert audit['checkpoint_sha256'] == reference['checkpoint']['checkpoint_sha256']
        assert audit['split'] == 'train' and audit['driver'] == 'speed-only'
        assert not audit['teacher_enabled'] and audit['replay_exact'] and audit['zero_rewards']
        for key in ('track_sha256', 'parent_id', 'seed', 'action_readout', 'approach_m'):
            assert audit[key] == calibrated[key]
        assert audit['native_ticks'] == 20 * audit['actions']
        assert audit['replay_sha256'] == digest(replay)
        assert read(replay)['all_recorded_outputs_exact']
        assert read(replay)['replayed_observations'] == 1 + audit['actions']

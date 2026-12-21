"""Keep transfer and calibration evidence independent of the training archive."""
import copy

import jax
import numpy as np
import pytest

from corsa_learning.visual_actor import camera, camera_init
from scripts.limit.calibrate import adjust
from scripts.showcase.comparison import scenes
from scripts.showcase.results import ROADS, SPEED, check_training, read, road_films


@pytest.fixture(autouse=True)
def local_arrays():
    # Other Dreamer tests enable a global host-transfer guard. These unit tests
    # use tiny NumPy inputs and compare outputs on the host.
    with jax.transfer_guard("allow"):
        yield


def test_speed_adjustment_changes_only_one_camera_output():
    weights = camera_init(367)
    before = copy.deepcopy(weights)
    tuned = adjust(weights)
    for name in weights:
        np.testing.assert_array_equal(weights[name], before[name])
    images = np.random.default_rng(3).integers(256, size=(8, 64, 64, 3), dtype=np.uint8)
    original = np.asarray(camera(weights, images))
    calibrated = np.asarray(camera(tuned, images))
    np.testing.assert_array_equal(calibrated[:, 0], original[:, 0])
    np.testing.assert_allclose(calibrated[:, 1], 1.04 * original[:, 1], atol=1e-5)


def test_reject_changed_camera():
    plan, data = read(SPEED / "plan.json"), read(SPEED / "training.json")
    check_training(plan, data)
    data["learners"]["exit6"]["camera_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Camera changed"):
        check_training(plan, data)


def test_comparison_uses_actual_starts_and_finishes():
    films = road_films()
    cuts = scenes(read(ROADS / "results.json"))
    assert [cut[3] for cut in cuts] == [300, 300, 150]
    for cut in cuts[:2]:
        left, right = cut[4]
        assert left[1] == right[1] == 0
        assert left[2] == films[left[0]]["frames"] < right[2]
    for name, first, last in cuts[2][4]:
        assert last == films[name]["frames"] == first + 150


def test_pose_replay_requires_strict_checks_before_all_corrections():
    from scripts.showcase.mux import synchronized

    sample = dict(recorded_pose=True, reference=False, frames=10, corrections=8,
                  max_position_error_m=1e-10, max_quaternion_delta=1e-12,
                  max_speed_error_mps=1e-9, max_yaw_error_rad_s=1e-9)
    assert synchronized(sample)
    for field, invalid in [('corrections', 9), ('max_position_error_m', 1e-6),
                           ('max_quaternion_delta', 1e-6), ('max_yaw_error_rad_s', 1e-5),
                           ('approximate_audio', True), ('reference', True)]:
        assert not synchronized({**sample, field: invalid}, approximate=True)


def test_approximate_audio_requires_opt_in_and_separate_bounds():
    from scripts.showcase.mux import synchronized

    sample = dict(max_speed_error_mps=0.00116, max_yaw_error_rad_s=0.0000582,
                  approximate_audio=True, first_drift_frame=2439, frames=2503)
    assert not synchronized(sample)
    assert synchronized(sample, approximate=True)
    assert not synchronized({**sample, 'max_speed_error_mps': .01}, approximate=True)
    assert not synchronized({**sample, 'max_yaw_error_rad_s': .001}, approximate=True)
    assert not synchronized({**sample, 'first_drift_frame': 2503}, approximate=True)
    assert not synchronized({**sample, 'approximate_audio': False}, approximate=True)

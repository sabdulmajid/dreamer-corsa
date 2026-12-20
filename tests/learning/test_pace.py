"""Check training-only geometry, speed planning, and synthetic feedback pairs."""
import numpy as np
import pytest

from corsa_learning.centerline_teacher import CenterlineTeacher
from scripts.pace.fit_pace_camera import Pace, profile
from scripts.pace.fit_pace_actor import control_labels, examples


def test_speed_plan_includes_braking_distance_across_lap_boundary():
    road, cfg = CenterlineTeacher(), Pace()
    speed = profile(road, cfg)
    assert len(speed) == int(road.length)
    assert speed.min() >= 13. and speed.min() < 16.
    assert speed.max() == cfg.max_speed_mps
    delta = np.roll(speed, -1) ** 2 - speed ** 2
    assert delta.min() >= -2 * cfg.brake_mps2 - 1e-8
    assert delta.max() <= 2 * cfg.acceleration_mps2 + 1e-8
    early = profile(road, Pace(reserve_m=30.))
    assert np.all(early <= speed + 1e-8)
    assert np.sum(early < speed - .5) > 10
    with pytest.raises(ValueError):
        Pace(brake_mps2=0.)


def test_steer_direction_and_overspeed_response():
    camera = np.array([[1., 15.], [-1., 15.], [1., 15.], [0., 0.], [7., 15.]])
    motion = np.array([[20., 0.], [20., 0.], [20., .2], [27., 0.], [26., .1]])
    control = control_labels(camera, motion, 35.)
    assert control.dtype == np.float32
    assert np.isfinite(control).all() and np.abs(control).max() <= 1.
    assert control[0, 0] > control[2, 0] > 0.
    assert control[0, 0] == -control[1, 0]
    assert control[0, 1] == control[1, 1] == 1.
    assert control[3, 1] < 0. and control[4, 1] < 0.


def test_counterfactual_motion_does_not_replace_recurrent_inputs():
    frozen = (np.zeros((8, 640), np.float32), np.zeros((8, 2), np.float32),
              np.tile(np.array([[7., .1]], np.float32), (8, 1)))
    originals = tuple(x.copy() for x in frozen)
    order = np.arange(8)
    latent, vision, motion, target = examples(frozen, np.random.default_rng(1), order, 35.)
    np.testing.assert_array_equal(latent, frozen[0])
    np.testing.assert_array_equal(vision, frozen[1])
    np.testing.assert_array_equal(motion[6:], frozen[2][6:])
    assert not np.array_equal(motion[:6], frozen[2][:6])
    np.testing.assert_array_equal(target, control_labels(vision, motion, 35.))
    for old, new in zip(originals, frozen):
        np.testing.assert_array_equal(old, new)

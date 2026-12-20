"""Protect line crossings, command alignment and camera changes in the post-run probes."""
import jax
import numpy as np
import pytest

from scripts.distill.analysis_alignment import compare, sample, timed
from scripts.distill.analysis_probe import camera_variants, stats


def observation(i, distance):
    return dict(info=dict(track_id='rwanda_official_short', vehicle='lc26', teacher_enabled=False,
                          native_out_lap=i == 0, track_s_m=distance, lateral_offset_m=0.5),
                state=dict(tick=20*i, speed_mps=30., yaw_rate=0.1, requested_action=[i/10., -.5]))


def test_pairs_decision_with_next_request_and_omits_approach_and_terminal():
    rows = [observation(i, d) for i, d in enumerate((5339., 1., 3., 5., 7.))]
    series = timed(rows)
    np.testing.assert_array_equal(series[:, 0], [1., 3., 5.])
    np.testing.assert_allclose(series[:, 1], 108.)
    np.testing.assert_allclose(series[:, 4], [.2, .3, .4])
    rows[1]['info']['teacher_enabled'] = True
    with pytest.raises(ValueError):
        timed(rows)


def test_reversal_and_sampling_gap():
    rows = [observation(i, d) for i, d in enumerate((5338., 2., 4., 3., 7.))]
    np.testing.assert_array_equal(timed(rows)[:, 0], [2., 4.])
    rows[2]['info']['track_s_m'] = 8.
    with pytest.raises(ValueError):
        timed(rows)


def test_different_lengths_use_common_interval_without_extrapolation():
    a = np.zeros((9, 6))
    a[:, 0] = np.arange(9) * 2.
    a[:, 1] = a[:, 0] * 10.
    b = a[:7].copy()
    b[:, 1] -= 8.
    assert sample(a, [5.])[0, 0] == 50.
    proof = compare(a, a, b)
    assert proof['stations'] == 2 and proof['last_station_m'] == 10
    delta = proof['mean_absolute_difference_from_motion04']
    assert delta['original55']['speed_kmh'] == 0
    assert delta['student']['speed_kmh'] == 8
    with pytest.raises(ValueError):
        sample(b, [15.])
    assert compare(a, a, a[:0]) == dict(stations=0, last_station_m=None)


def test_shifts_keep_edge_columns_and_crop_replacement_is_local_to_frame():
    image = np.broadcast_to(np.arange(64, dtype=np.uint8)[None, None, :, None], (2, 64, 64, 3)).copy()
    image[1, 12:36] = 77
    left, right, blank = jax.device_get(jax.jit(camera_variants)(jax.device_put(image)))
    np.testing.assert_array_equal(left[:, :, :-3], image[:, :, 3:])
    np.testing.assert_array_equal(right[:, :, 3:], image[:, :, :-3])
    np.testing.assert_array_equal(left[0, :, -3:], 63)
    np.testing.assert_array_equal(right[0, :, :3], 0)
    np.testing.assert_array_equal(blank[:, :12], image[:, :12])
    np.testing.assert_array_equal(blank[:, 36:], image[:, 36:])
    np.testing.assert_array_equal(blank[0, 12:36], 32)
    np.testing.assert_array_equal(blank[1, 12:36], 77)


def test_action_change_statistics_include_unchanged_decisions():
    a = np.array([[.2, .001], [0., 0.]])
    summary = stats(a, np.zeros_like(a))
    assert summary['fraction_above_0_01'] == [.5, 0.]
    assert summary['mean_absolute'] == [.1, .0005]
    with pytest.raises(ValueError):
        stats(a, a[:1])
    a[0, 0] = np.nan
    with pytest.raises(ValueError):
        stats(a, a)

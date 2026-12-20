"""Camera geometry, split and readout invariants for the RISE size study."""
import jax
import numpy as np
import pytest

from corsa_learning.visual_actor import camera_init, road_features
from scripts.resolution.study import (
    BATCH, END, GAP, LOOKAHEAD, PACE, SIZES, START, TEST, TRAIN, axes, crop,
    features, labels, predict, score, split)


def test_scoring_partitions_and_lookahead_are_disjoint():
    assert set(TRAIN).isdisjoint(TEST)
    s = np.arange(5340)
    known, hidden = split(s)
    assert np.array_equal(s[hidden], np.arange(START, END))
    assert not (known & hidden).any()
    assert (~(known | hidden)).sum() == 2 * GAP
    # Include 4 m on either side of the curvature estimate and interpolation margin.
    braking = PACE.max_speed_mps**2 / (2 * PACE.brake_mps2) + PACE.reserve_m
    accel = PACE.max_speed_mps**2 / (2 * PACE.acceleration_mps2)
    assert max(braking, accel, LOOKAHEAD) + 6 < GAP
    assert len(TRAIN) == 3 and BATCH > 0


@pytest.mark.parametrize('size', SIZES)
def test_same_field_of_view_and_center_sample(size):
    # Reference uses independently computed coordinates on a simple ramp.
    image = np.zeros((720, 1280, 3), np.uint8)
    image[:, :, 0] = np.arange(1280) // 6
    image[:, :, 1] = np.arange(720)[:, None] // 3
    view = crop(image, axes(size))
    assert view.shape == (3*size//8, size, 3)
    x = ((np.arange(size) + .5) * 1280/size - .5) / 6
    y = ((np.arange(3*size//16, 9*size//16) + .5) * 720/size - .5) / 3
    # Each source pixel is quantized before bilinear interpolation.
    np.testing.assert_allclose(view[0, :, 0], x, atol=1.5)
    np.testing.assert_allclose(view[:, 0, 1], y, atol=1.5)


def test_64_matches_native_camera_path_and_flips_sign():
    x = np.random.default_rng(42).integers(0, 256, size=(2,24,64,3),dtype=np.uint8)
    w = jax.device_put(camera_init(367))
    batch = jax.device_put(x)
    probe = jax.device_get(jax.jit(features)(w, batch))
    native = jax.device_get(jax.jit(road_features)(w, batch))
    np.testing.assert_allclose(probe, native, rtol=1e-6, atol=1e-6)
    first = jax.device_get(predict(w, batch))
    flipped = jax.device_get(predict(w, jax.device_put(x[:,:,::-1])))
    np.testing.assert_allclose(first, flipped * [-1,1], atol=1e-5)


def test_bearing_labels_come_from_vehicle_pose_and_centerline():
    # Local +X points left. If the vehicle is left of the line, its aim is right.
    class Road:
        positions = np.array([[0,0,0],[0,0,100]])
        distance = np.array([0,100])
        length = 101
    rows = [dict(info=dict(track_s_m=5), state=dict(position=[x, 0, 5],
                  quaternion=[0,0,0,1])) for x in (0,35,-35)]
    y = labels(Road(), np.full(101, 20), rows, np.arange(3))
    np.testing.assert_allclose(y[:,0], [0,45,-45])
    np.testing.assert_allclose(y[:,1], 72)
    metrics = score(y, y)
    assert metrics == dict(bearing_mae_deg=0, pace_mae_kmh=0, bend_sign_accuracy=1, bends=2)
    with pytest.raises(ValueError, match='nonfinite'):
        score(y, np.full_like(y, np.nan))


def test_upstream_decoder_and_encoder_grid_match_report(capsys):
    import json
    from corsa_env import ROOT
    from scripts.resolution.shapes import main
    main()
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads((ROOT/'evidence/resolution/shapes.json').read_bytes())


def test_report_pairs_matching_seeds_and_weights_drivers_equally():
    from scripts.resolution.report import rows
    data = dict(smoke=False, test=TEST, seeds=[2,3], results=[])
    for seed in data['seeds']:
        for size in SIZES:
            scores = {name + '_hidden': dict(bearing_mae_deg=i, pace_mae_kmh=seed,
                      bend_sign_accuracy=.75) for i,name in enumerate(TEST)}
            data['results'].append(dict(seed=seed, width=size, camera_ms=.5, step_ms=2, scores=scores))
    assert list(rows(data, 'hidden')) == [(size, .5, 2.5, .75, .5, 2) for size in SIZES]
    data['results'].pop()
    with pytest.raises(ValueError, match='Missing'):
        list(rows(data, 'hidden'))



def test_public_results_cover_each_fit_and_use_only_allowed_recordings():
    from hashlib import sha256
    from corsa_env import ROOT
    from scripts.resolution.report import REPORT, rows
    import json

    data = json.loads(REPORT.read_bytes())
    assert data['script_sha256'] == sha256((ROOT/'scripts/resolution/study.py').read_bytes()).hexdigest()
    assert tuple(data['train']) == TRAIN and tuple(data['test']) == TEST
    assert set(data['inputs']) == set(TRAIN+TEST)
    assert data['hidden_m'] == [START, END] and data['buffer_m'] == GAP
    assert data['batch_size'] == BATCH and data['seeds'] == [367, 368, 369]
    assert data['updates'] == 600 and data['parameters'] == 44652
    assert len(data['results']) == len(SIZES)*len(data['seeds'])
    for key in TRAIN+TEST:
        audit = json.loads((ROOT/f'evidence/pace/{key}-audit.json').read_bytes())
        video = audit['video'] if key != 'dreamer-55' else audit['episodes'][0]
        assert data['inputs'][key]['video_sha256'] == video['native_video_sha256']
        assert (data['inputs'][key]['hidden'] == 0) == (key in TRAIN)
    for group in ('known', 'hidden'):
        assert all(np.isfinite(row).all() for row in rows(data, group))

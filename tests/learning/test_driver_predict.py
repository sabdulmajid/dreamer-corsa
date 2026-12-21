"""Check offline forecast inputs, timing, plot pixels and error units without a game."""
import json

import numpy as np
from PIL import Image
import pytest

from scripts.driver import predict


def samples():
    return [dict(image=np.full((64, 64, 3), i, np.uint8),
                 proprio=np.array([i, i / 20], np.float32),
                 action=np.array([i / 64, -i / 64], np.float32)) for i in range(64)]


def test_offline_forecast_alignment_and_pixel_provenance(tmp_path, monkeypatch):
    data = samples()
    weights = tmp_path / 'weights.npz'

    def decode(path, context, prev, commands, seed):
        assert path == weights and seed == 3
        assert set(context) == {'image', 'proprio'}
        for k in context:
            np.testing.assert_array_equal(context[k][0], [r[k] for r in data[:32]])
        np.testing.assert_array_equal(prev[0, 0], [0, 0])
        np.testing.assert_array_equal(prev[0, 1:], [r['action'] for r in data[:31]])
        np.testing.assert_array_equal(commands[0], [r['action'] for r in data[31:63]])
        return dict(image=context['image'] + 100, proprio=context['proprio'].copy())

    monkeypatch.setattr(predict, '_decode', decode)
    result = predict.predict(weights, data, tmp_path, 3)
    assert json.loads((tmp_path / 'forecast.json').read_text()) == result
    assert result['commands_steer_signed_pedal'] == [r['action'].tolist() for r in data[31:63]]
    assert set(result['dreamer']['steps']) == {'1', '8', '16', '32'}
    assert result['dreamer']['mean'] == pytest.approx(
        dict(rgb_mae_0_255=68, speed_mae_kmh=32*3.6, yaw_rate_mae_rad_s=1.6))
    assert result['repeat_last']['mean']['rgb_mae_0_255'] == 16.5
    assert result['repeat_last']['steps']['1']['speed_mae_kmh'] == pytest.approx(3.6)
    assert result['repeat_last']['steps']['32']['rgb_mae_0_255'] == 32
    with Image.open(tmp_path / 'forecast.png') as chart:
        for col, step in enumerate((1, 8, 16, 32)):
            for row, pixel in enumerate((31+step, 99+step, 31)):
                x, y = 241 + 208*col, 124 + 235*row
                assert chart.crop((x, y, x+192, y+192)).getextrema() == ((pixel, pixel),) * 3
    with pytest.raises(FileExistsError):
        predict.predict(weights, data, tmp_path, 3)


def test_decoder_inputs_exclude_later_observations_and_last_action():
    data = samples()
    context, previous, commands, truth = predict._window(data)
    for row in data[32:]:
        row['image'][:] = 255
        row['proprio'][:] = 0
    data[-1]['action'][:] = -1
    obs, prev, cmd, targets = predict._window(data)
    for key in context:
        np.testing.assert_array_equal(context[key], obs[key])
        assert not np.array_equal(truth[key], targets[key])
    np.testing.assert_array_equal(previous, prev)
    np.testing.assert_array_equal(commands, cmd)


@pytest.mark.parametrize('fault', ['short', 'long', 'wrong_type', 'resolution', 'nonfinite',
                                   'extra_field', 'range'])
def test_malformed_window(fault):
    rows = samples()
    if fault == 'short':
        rows.pop()
    elif fault == 'long':
        rows.append(rows[-1])
    elif fault == 'wrong_type':
        rows[0]['proprio'] = rows[0]['proprio'].astype(np.float64)
    elif fault == 'resolution':
        rows[0]['image'] = rows[0]['image'][::2]
    elif fault == 'nonfinite':
        rows[32]['proprio'][0] = np.nan
    elif fault == 'extra_field':
        rows[0]['track_id'] = 'unexpected'
    else:
        rows[31]['action'][0] = 1.01
    with pytest.raises(ValueError):
        predict._window(rows)

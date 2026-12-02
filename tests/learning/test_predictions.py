"""Check window boundaries and action/frame indices without training a model."""
import argparse
import json
from types import SimpleNamespace
import numpy as np
import pytest
from corsa_learning import evaluate, video


class RecordedReport:
    """Report fixture that exposes precisely which sequence the adapter supplies."""
    config = SimpleNamespace(seed=7)
    train_sharded = 'test-train-sharding'
    train_mirrored = 'test-seed-sharding'

    def stream(self, source):
        raise AssertionError('One-shot prediction exports must not start prefetch')

    def _seeds(self, counter, sharding):
        self.report_counter = counter
        assert sharding == self.train_mirrored
        return np.array([counter % (2**32), self.config.seed], np.uint32)

    def init_report(self, batch):
        return None

    def report(self, carry, data):
        self.data = data
        images = data['image'][0, 1:]
        # Native layout: true / predicted / error rows, with one outer border.
        grid = np.concatenate([images, images, images], axis=1)
        grid = np.pad(grid, ((0, 0), (2, 2), (2, 2), (0, 0)))
        return carry, {'openloop/image': grid}


@pytest.fixture(autouse=True)
def report_device_fixture(monkeypatch):
    monkeypatch.setattr(evaluate.dreamer_internal, 'device_put', lambda data, _: data)


def episode(length=12):
    return [{'image': np.full((64, 64, 3), t, np.uint8),
             'action': np.array([t / 20, -t / 20], np.float32),
             'is_first': np.bool_(t == 0), 'is_last': np.bool_(t == length - 1),
             'dyn/deter': np.array([t], np.float32)} for t in range(length)]


def test_later_window_preserves_action_and_observation_indices(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, 'encode_video', lambda *a: None)
    agent = RecordedReport()
    cfg = SimpleNamespace(report_length=4, replay_context=1, batch_size=2, seed=7)
    rows = episode()
    result = evaluate.export_predictions(agent, cfg, rows, tmp_path, start_step=3)
    arrays = np.load(tmp_path / 'prediction-report.npz')
    np.testing.assert_array_equal(arrays['openloop_image'][:4, 2:66, 2:66],
                                  np.stack([row['image'] for row in rows[4:8]]))
    np.testing.assert_array_equal(arrays['actions'], np.stack([row['action'] for row in rows[3:8]]))
    np.testing.assert_array_equal(arrays['action_indices'], np.arange(3, 8))
    np.testing.assert_array_equal(arrays['observation_indices'], np.arange(4, 8))
    np.testing.assert_array_equal(agent.data['dyn/deter'][0, 0], rows[3]['dyn/deter'])
    assert result['trajectory_observation_indices'] == [4, 7]
    assert result['future_action_indices'] == [5, 6]
    assert result['origin_step'] == 6
    assert result['last_observed_step'] == 5
    assert result['recurrent_context']['observation_history_indices'] == [0, 3]
    assert result['report_rng']['seed'] == 7
    assert result['report_rng']['counter'] == 1000000000003
    assert agent.report_counter == 1000000000003


def test_index_keeps_legacy_path_and_reports_unavailable_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, 'encode_video', lambda *a: None)
    cfg = SimpleNamespace(report_length=4, replay_context=1, batch_size=2, seed=7)
    legacy, index = evaluate.export_prediction_windows(RecordedReport(), cfg, episode(), tmp_path, [0, 3, 200])
    assert legacy['available']
    assert (tmp_path / 'prediction.json').exists()
    assert (tmp_path / 'predictions/step-000003/prediction-report.npz').exists()
    assert index['windows'][0]['video_path'] == 'predicted-vs-actual.mp4'
    assert index['windows'][1]['metadata_path'] == 'predictions/step-000003/prediction.json'
    skipped = index['windows'][2]
    assert not skipped['available'] and skipped['video_path'] is None
    assert 'beyond' in skipped['reason']
    metadata = json.loads((tmp_path / skipped['metadata_path']).read_text())
    assert metadata['available_observations'] == 0
    assert metadata['required_observations'] == 5
    assert json.loads((tmp_path / 'prediction-index.json').read_text()) == index


def test_window_never_crosses_episode_reset(tmp_path):
    cfg = SimpleNamespace(report_length=4, replay_context=1, batch_size=2, seed=7)
    rows = episode()
    rows[5]['is_first'] = np.bool_(True)
    result = evaluate.export_predictions(None, cfg, rows, tmp_path, start_step=3)
    assert not result['available']
    assert result['reason'] == 'Window crosses an episode boundary'


def test_report_counter_uses_episode_and_window_without_consuming_training_counter(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, 'encode_video', lambda *a: None)
    cfg = SimpleNamespace(report_length=4, replay_context=1, batch_size=2, seed=7)
    agent = RecordedReport()
    agent.n_batches = SimpleNamespace(value=12345)
    agent.n_actions = SimpleNamespace(value=67890)
    result = evaluate.export_predictions(agent, cfg, episode(), tmp_path, 3, episode_index=2)
    assert result['report_rng']['counter'] == 1000002000003
    assert agent.report_counter == 1000002000003
    assert agent.n_batches.value == 12345
    assert agent.n_actions.value == 67890


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_report_rejects_nonfinite_inputs(value):
    with pytest.raises(FloatingPointError, match='proprio'):
        evaluate.prediction_report_batch(RecordedReport(),
            {'proprio': np.array([value], np.float32)}, 0)


@pytest.mark.parametrize('text', ['', '-1', '1,,2', '0,1.2', 'one'])
def test_bad_start_steps_rejected(text):
    with pytest.raises(argparse.ArgumentTypeError):
        evaluate.prediction_start_steps(text)


def test_start_steps_keep_user_order_without_duplicates():
    assert evaluate.prediction_start_steps('200,0,200,400') == [200, 0, 400]


def test_video_uses_absolute_time_and_preserves_image_rows(monkeypatch):
    labels = []
    class Draw:
        def text(self, position, text, **kwargs):
            labels.append(text)
            assert kwargs['font'].size == 18
    monkeypatch.setattr(video.ImageDraw, 'Draw', lambda _: Draw())
    grid = np.zeros((4, 196, 68, 3), np.uint8)
    grid[:, 2:66, 2:66] = 10
    grid[:, 66:130, 2:66] = 20
    frames = list(video.prediction_frames(grid, 64, 4, first_observation_step=201))
    assert frames[0].shape == (600, 1024, 3)
    assert (frames[0][88:, :512] == 10).all()
    assert (frames[0][88:, 512:] == 20).all()
    assert any('Episode t=8.04s (step 201)' in text for text in labels)
    assert any('future starts at 8.12s' in text for text in labels)

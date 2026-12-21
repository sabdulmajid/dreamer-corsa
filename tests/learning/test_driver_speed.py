"""Validate the WATcloud speed comparison without downloading a checkpoint or film."""
import json
import shutil

import pytest

from scripts.driver import verify_speed as speed


def test_recorded_laps():
    times = speed.verify()
    assert times['1.04'] == 107380
    assert times['1.08'] == 106518
    assert times['1.12'] == 105766


def test_off_track_has_no_time():
    # Use a genuine rejected attempt from the prior study.
    sprint = speed.read(speed.PREVIOUS / 'training.json')['learners']['sprint6']
    assert speed.check_result(speed.PREVIOUS / 'sprint', speed.read(speed.DATA / 'plan.json'),
                              sprint, 'sprint6') is None


@pytest.mark.parametrize(('file', 'field', 'value'), [
    ('plan', 'new_gains', [1.08]),
    ('calibrations', 'runs.rise112.speed_weights_sha256', '0' * 64),
    ('calibrations', 'runs.rise108.status', 'pending'),
    ('calibrations', 'runs.rise112.status', 'pending'),
    ('rise112/film', 'replay.video_sha256', '0' * 64),
    ('rise112/evaluation-protocol', 'teacher_enabled', True),
    ('rise112/checked', 'gain', 1.08),
    ('rise108/checked', 'source_checkpoint', '0' * 64),
    ('rise108/checked', 'actor_sha256', '0' * 64),
    ('rise108/checked', 'additional_updates', 1),
    ('rise108/evaluation-protocol', 'success_selected_retry', True),
    ('rise108/policy-replay-audit', 'attempts.0.comparisons.action.unequal_values', 1),
    ('rise108/policy-replay-audit', 'attempts.0.comparisons.dyn/stoch.exact_equal', False),
    ('rise108/results', 'attempts.0.off_track_time_s', .002),
    ('rise108/results', 'attempts.0.wall_contact_time_s', .002),
    ('rise108/results', 'app_commit', '0' * 40),
    ('rise108/results', 'teacher_enabled', True),
    ('rise108/compact', 'native_ms', 106517),
    ('rise108/profile', 'sector_ms', [27693, 38702, 40122]),
    ('rise108/splits', 'peak_kmh', 320.0),
    ('rise108/film', 'replay.source_sha256', '0' * 64),
    ('rise108/film', 'replay.max_speed_error_mps', .1),
])
def test_inconsistent_record(tmp_path, file, field, value):
    folder = shutil.copytree(speed.DATA, tmp_path / 'speed8')
    path = folder / (file + '.json')
    record = current = speed.read(path)
    *parts, key = field.split('.')
    for part in parts:
        current = current[int(part) if part.isnumeric() else part]
    current[key] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        speed.verify(folder)


def test_reject_mislabeled_gpu_result(tmp_path):
    folder = shutil.copytree(speed.DATA, tmp_path / 'speed8')
    shutil.copyfile(folder / 'rise108/compact.json', folder / 'rise112/compact.json')
    with pytest.raises(ValueError):
        speed.verify(folder)


def test_wrong_movie(tmp_path):
    video = tmp_path / 'other.mp4'
    video.write_bytes(b'unrelated')
    with pytest.raises(ValueError, match='MP4'):
        speed.verify(film=video)


def test_local_cpu_failure_cannot_replace_the_gpu_attempt(tmp_path):
    assert speed.verify_cpu() is None
    trial = tmp_path / 'cpu'
    shutil.copytree(speed.DATA / 'apple-m2', trial)
    with pytest.raises(ValueError, match='Different GPU runtime'):
        speed.check_replay(trial, 2483)
    report = speed.read(trial / 'portable.json')
    report['fixed_observations'] -= 1
    (trial / 'portable.json').write_text(json.dumps(report))
    with pytest.raises(ValueError, match='Portable CPU replay'):
        speed.verify_cpu(trial)

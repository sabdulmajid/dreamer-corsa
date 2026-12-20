"""Check evidence identity, telemetry alignment and untampered chapter lengths."""
from pathlib import Path

import pytest

from scripts.distill import compare


def test_unseen_pair_only():
    declared = compare.read_json(compare.PROTOCOL)
    pair = dict(status='frozen_before_transfer', protocol_sha256=compare.digest(compare.PROTOCOL),
                venues_sha256=compare.digest(compare.HERE / 'venues.json'),
                learners={'baseline': dict(checkpoint_sha256=declared['frozen_baseline_sha256']),
                          'student': dict(checkpoint_sha256='1'*64)})
    compare.check_pair(pair, declared)
    with pytest.raises(ValueError, match='contract'):
        compare.check_pair(pair, dict(declared, tests=declared['exposed']))
    with pytest.raises(ValueError, match='contract'):
        compare.check_pair(dict(pair, venues_sha256='0'*64), declared)
    pair['learners']['student'] = pair['learners']['baseline']
    with pytest.raises(ValueError, match='checkpoints'):
        compare.check_pair(pair, declared)


def test_readings_follow_applied_controls_and_peak():
    def row(time, speed, ticks):
        return dict(state=dict(speed_mps=speed), info=dict(
            native_physics_time_ms=time, valid_progress_m=time/100, applied_controls_per_tick=ticks))

    accel = dict(throttle=.7, brake=0, steer=.2)
    brake = dict(throttle=0, brake=.8, steer=-.3)
    values = list(compare.readings([row(0, 5, []), row(40, 10, [accel]), row(80, 5, [accel, brake])]))
    assert values == [compare.Reading(0, 18, 18, 0, 0, 0, 0),
                      compare.Reading(40, 36, 36, .4, .7, 0, .2),
                      compare.Reading(80, 18, 36, .8, 0, .8, -.3)]


def drive(role, n):
    frames = tuple(compare.Reading(i*40, 18, 18, i*.2, .5, 0, 0) for i in range(n))
    return compare.Drive(Path(role), frames,
                         dict(role=role, reason='collision' if role == 'baseline' else 'off_track'))


@pytest.mark.parametrize('left,right', [(2, 5), (5, 2), (3, 3)])
def test_all_frames_and_terminal_holds(monkeypatch, left, right):
    class CameraIndex:
        def __init__(self, i):
            self.i = i

        def reformat(self, *, width, height):
            assert (width, height) == (640, 360)
            return self.i

    def decode(source, start, count):
        assert start == 0 and count == len(source.frames)
        return (CameraIndex(i) for i in range(count))

    monkeypatch.setattr(compare, 'decode', decode)
    monkeypatch.setattr(compare, 'panel', lambda track, pair, i: (track, i))
    monkeypatch.setattr(compare, 'compose', lambda feeds, data, top: (*data, *feeds))
    pair = (drive('baseline', left), drive('student', right))
    result = list(compare.render({track: pair for track in compare.TRACKS}))
    assert result == [(track, i, min(i, left-1), min(i, right-1))
                      for track in compare.TRACKS for i in range(max(left, right)+2*compare.FPS)]


def test_stopped_time_and_reason_remain_visible(monkeypatch):
    labels = []
    monkeypatch.setattr(compare, 'text', lambda d, x, y, label, *args, **kwargs: labels.append(label))
    pair = drive('baseline', 2), drive('student', 5)
    compare.panel('okayama_piper', pair, 3)
    assert {'Stopped · collision', 'Driving', '0:00.040', '0:00.120'} <= set(labels)
    labels.clear()
    compare.panel('okayama_piper', pair, 20)
    assert 'Driving' not in labels
    assert {'Stopped · collision', 'Stopped · off track', '0:00.040', '0:00.160'} <= set(labels)


def test_never_overwrite_input_evidence(tmp_path):
    artifact = tmp_path / 'transfer.json'
    artifact.write_text('preserve')
    with pytest.raises(ValueError):
        compare.compare(tmp_path, artifact)
    with pytest.raises(FileExistsError):
        compare.compare(tmp_path, artifact.with_suffix('.mp4'))
    assert artifact.read_text() == 'preserve'

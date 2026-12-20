"""Constructed audit fixtures. No fixture is a performance result."""
import io
import json

import numpy as np
import pytest
from PIL import Image

from corsa_learning.native_video import NativeCanvasRecorder
from scripts.pace.audit_motion import (
    braking_zones, check_settings, check_video, compare_feedback, metrics, replay, timed_window,
)


def clock_fixture():
    # Two line crossings at 30 and 110 ms. The first and final 40 ms
    # commands therefore contribute 5 and 15 native ticks respectively.
    rows = []
    for i, s in enumerate([5339., 1., 5339., 1.]):
        p = [0., 1., 0., -.5][i]
        controls = [dict(requested_action=[0., p], throttle=max(0, p), brake=max(0, -p))
                    for _ in range(20)] if i else []
        info = dict(track_s_m=s, native_lap_invalid=False, first_failure_tick=None,
                    native_current_lap_ms=[0, 10, 50, 10][i], native_out_lap=i == 0,
                    valid_progress_m=[0, 2, 5340, 5342][i], applied_controls_per_tick=controls)
        rows.append(dict(info=info, state=dict(speed_mps=[90., 30., 20., 15.][i]),
                         output=dict(action=[0., [1., 0., -.5, 0.][i]])))
    rows[-1]['info'].update(environment='actual_librecorsa_drive_session_v1',
        mode='agent', controller_kind='external_agent', teacher_enabled=False,
        ai_autopilot=False, native_ai_execution_enabled=False, lap_count=1,
        native_last_lap_valid=True, native_lap_count_at_reset=1, native_lap_count=2,
        termination_reason='lap_complete', lap_valid=True, off_track_time_s=0,
        wall_contact_time_s=0, native_last_lap_ms=80, native_sector_times_ms=[20, 20, 40],
        native_lap_summary=dict(valid=True, autopilot=False, lapTimeMs=80,
                                sectorTimesMs=[20, 20, 40]))
    return rows


def test_native_clock_trims_ticks_outside_timed_lap():
    rows = clock_fixture()
    assert timed_window(rows) == (15, 55)
    result = metrics(rows)
    assert result['timed_ticks'] == 40
    assert result['peak_kmh'] == 108. and result['minimum_kmh'] == 72.
    assert result['applied_throttle_ge_95_pct'] == 12.5
    assert result['requested_brake_ge_05_pct'] == 37.5


@pytest.mark.parametrize('index,key,value', [
    (1, 'native_lap_invalid', True), (2, 'native_current_lap_ms', 52),
    (3, 'native_current_lap_ms', 8), (1, 'track_s_m', 5339.),
    (3, 'teacher_enabled', True), (3, 'ai_autopilot', True),
    (3, 'wall_contact_time_s', .002), (3, 'native_sector_times_ms', [18, 20, 40]),
])
def test_clock_rejects_timing_and_controller_mismatches(index, key, value):
    rows = clock_fixture()
    rows[index]['info'][key] = value
    with pytest.raises(ValueError):
        timed_window(rows)


def test_merge_braking_pulses_and_ignore_minor_speed_change():
    rows = [dict(info=dict(track_s_m=i, valid_progress_m=i),
                 state=dict(speed_mps=max(20, 40-i)),
                 output=dict(action=[0., -.2 if i in (2, 9, 35) else .1])) for i in range(45)]
    zones = braking_zones(rows, 0, 880)
    assert len(zones) == 1
    zone = zones[0]
    assert zone['brake_start_m'] == 2 and zone['sampled_minimum_m'] == 20
    assert zone['distance_to_minimum_m'] == 18 and zone['minimum_kmh'] == 72.


def test_replay_requires_recorded_command_and_actual_sensor_history(tmp_path):
    model = tmp_path / 'model.json'
    model.write_text(json.dumps(dict(kind='rise-motion-v1',
        weights=[[i, 5, 0, 0, .5, 0] for i in range(12)],
        gain=dict(speed=.25, look=.4, cross=.6, turn=.35, **{'lambda': .1}))))
    output = dict(id=1, ok=True, targetV=5, targetR=0, distance=0, feedback=0,
                  correction=0, action=[0, .5])
    actual = [dict(requested_action=[0, .5]) for _ in range(20)]
    rows = [dict(state=dict(speed_mps=5., yaw_rate=0.), output=output),
            dict(state=dict(requested_action=[0, .5]), output=None,
                 info=dict(applied_controls_per_tick=actual))]
    np.testing.assert_array_equal(replay(model, rows)[0], output['action'])
    rows[0]['state']['speed_mps'] = 6.
    with pytest.raises(ValueError, match='Sensor-only'):
        replay(model, rows)
    rows[0]['state']['speed_mps'] = 5.
    actual[7]['requested_action'] = [0., .6]
    with pytest.raises(ValueError, match='substitution'):
        replay(model, rows)


def test_compare_feedback_uses_odometer_not_step_and_respects_saturation():
    model = dict(weights=[[0., 4., 0., 0., .5, 0.], [1., 6., 0., .5, 1., 0.]])
    records = [
        dict(state=dict(speed_mps=5.), output=dict(distance=0., targetV=4., targetR=0.)),
        dict(state=dict(speed_mps=5.), output=dict(distance=.2, targetV=4.4, targetR=0.)),
        dict(output=None)]
    actions = np.array([[0., .5], [.15, 1.], [0., 0.]], np.float32)
    detail = compare_feedback(model, records, actions)
    assert detail['decisions'] == 2
    assert detail['steering']['mean_absolute_change'] == pytest.approx(.025)
    assert detail['signed_pedal']['mean_absolute_change'] == pytest.approx(.2)
    assert detail['signed_pedal']['decisions_with_change_ge_0_01'] == 1
    records[1]['output']['distance'] = 1.
    with pytest.raises(ValueError, match='distance'):
        compare_feedback(model, records, actions)


def test_only_seven_numeric_training_corner_targets_are_permitted():
    expert = dict(line=.8, grip=1.1, front=1.2)
    model = dict(gain=dict(speed=.25, look=.4, cross=.6, turn=.35, **{'lambda': .1}), expert=expert)
    check_settings(model)
    expert['corner'] = [1.1] * 7
    check_settings(model)
    for invalid in ([1.] * 6, [1.] * 8, [0.] * 7, ['private'] * 7, [True] * 7):
        expert['corner'] = invalid
        with pytest.raises(ValueError, match='corner'):
            check_settings(model)


def test_video_must_show_saved_camera_not_another_capture(tmp_path):
    def capture(folder, gray):
        out = NativeCanvasRecorder(folder)
        rows = []
        images = np.full((2, 64, 64, 3), gray, dtype=np.uint8)
        for i in range(2):
            img = io.BytesIO()
            Image.new('RGB', (1280, 720), (gray,) * 3).save(img, format='PNG')
            state = dict(episode_id=1, step_id=i, tick=20 * i, sim_time=i * .04)
            info = dict(environment='actual_librecorsa_drive_session_v1', vehicle='lc26',
                        track_id='rwanda_official_short', track_length_m=5340, camera='tv_pod',
                        renderer='original_DriveSession_WebGL_postFX', fidelity={}, valid_progress_m=i)
            out.add(img.getvalue(), state, info, images[i])
            rows.append(dict(state=state, info=info))
        out.close()
        return rows, images

    rows, images = capture(tmp_path, 45)
    assert check_video(tmp_path, rows, images)['native_video_frames_verified'] == 2
    capture(tmp_path / 'other', 210)
    (tmp_path / 'native-canvas.mp4').write_bytes((tmp_path / 'other/native-canvas.mp4').read_bytes())
    with pytest.raises(ValueError, match='inconsistent with camera'):
        check_video(tmp_path, rows, images)

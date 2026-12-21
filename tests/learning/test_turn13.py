import math

import pytest

from scripts.driver.turn13 import sample


def frame(step, distance, *, approach=False):
    return {
        'info': dict(track_id='rwanda_official_short', native_out_lap=approach,
                     teacher_enabled=False, track_s_m=distance,
                     lateral_offset_m=-2.5, off_track_time_s=0),
        'state': dict(step_id=step, speed_mps=40, yaw_rate=math.pi/6,
                      requested_action=[.1, -.8]),
    }


def test_nearest_timed_sample_and_units():
    rows = [frame(0, 4650, approach=True), frame(20, 4649.3), frame(21, 4650.4)]
    assert sample(rows, 4650) == dict(step=21, position_m=4650.4, forward_kmh=144.,
                                    turn_deg_s=30., offset_m=-2.5, steering=.1,
                                    pedal=-.8, off_track_s=0.)


def test_never_fill_a_missing_section_or_accept_a_teacher():
    rows = [frame(75, 4600.)]
    assert sample(rows, 4650) is None
    rows[0]['info']['teacher_enabled'] = True
    with pytest.raises(ValueError, match='unaided'):
        sample(rows, 4600)

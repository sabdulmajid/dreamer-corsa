"""Exercise both development gates and the provenance of the repeated laps."""
import pytest

from scripts.matrix8.pace_results import read, verify, verify_film


def test_four_laps_and_film():
    repeat = read('matrix8/pace/repeats.json')
    assert verify(read('matrix8/pace/development.json'), repeat) == 9283
    verify_film(repeat['attempts']['north']['audit'], read('matrix8/pace/film.json'))


@pytest.mark.parametrize('fault', ['gains', 'missing', 'gate', 'actor', 'course', 'replay', 'contact'])
def test_reject_changed_trial(fault):
    development = read('matrix8/pace/development.json')
    repeat = read('matrix8/pace/repeats.json')
    row = repeat['attempts']['north']
    if fault == 'gains':
        repeat['camera']['gains'][0] = 0
    elif fault == 'missing':
        repeat['attempts'].pop('south')
    elif fault == 'gate':
        development['attempts']['park']['audit']['native_lap_ms'] = 94910
    elif fault == 'actor':
        row['audit']['checkpoint_sha256'] = '0' * 64
    elif fault == 'course':
        row['audit']['track_id'] = repeat['attempts']['south']['audit']['track_id']
    elif fault == 'replay':
        row['replay']['comparisons']['action']['unequal_values'] = 1
    else:
        row['audit']['contact_s'] = .002
    with pytest.raises(ValueError):
        verify(development, repeat)


@pytest.mark.parametrize('fault', ['source', 'edit', 'audio'])
def test_reject_mismatched_film(fault):
    audit = read('matrix8/pace/repeats.json')['attempts']['north']['audit']
    film = read('matrix8/pace/film.json')
    if fault == 'source':
        film['replay']['source_sha256'] = '0' * 64
    elif fault == 'edit':
        film['relabel']['verification']['checked_frames'] -= 1
    else:
        film['replay']['max_speed_error_mps'] = .1
    with pytest.raises(ValueError):
        verify_film(audit, film)

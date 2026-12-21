"""Check original settings, retain failed trials and reject incomplete replays."""
import pytest
from scripts.matrix8.results import read, verify_rise, verify_roads


def test_cross_checks():
    assert verify_roads(read('matrix8/roads.json')) == 904
    assert verify_rise(read('matrix8/rise.json')) == 132


@pytest.mark.parametrize('fault', ['missing', 'relabel', 'replay', 'score'])
def test_reject_faulty_speed_adjustment(fault):
    data = read('matrix8/roads.json')
    row = data['attempts'][0]
    if fault == 'missing':
        data['attempts'].pop()
    elif fault == 'relabel':
        row['audited']['track_id'] = 'different-track'
    elif fault == 'replay':
        row['replay']['comparisons']['action']['unequal_values'] = 1
    else:
        row['audited']['native_lap_ms'] = 94000
    with pytest.raises(ValueError):
        verify_roads(data)


def test_road_edge_calibration_is_required():
    data = read('matrix8/rise.json')
    data['launcher']['calibration_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='Different road-edge'):
        verify_rise(data)

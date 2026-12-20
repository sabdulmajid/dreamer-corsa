"""Only timing arithmetic is synthetic. The public split table comes from the real recordings."""
import json

import pytest

from scripts.pace.gap import LENGTH, PROOF, crossings, intervals


def test_marker_interpolation_and_wrapped_finish():
    points = [(10*s, s%LENGTH, 100+s/10) for s in range(2,LENGTH+3,4)]
    # The first and last samples fall after each timing line.
    start, marker, finish = crossings(points,53402,[101])
    assert start[:2] == (0,100.2)
    assert marker == (1010,110.1,980,1020)
    assert finish == (53402,634.0,53402,53402)
    points[1] = points[0]
    with pytest.raises(ValueError, match='Gaps or reversals'):
        crossings(points,53402,[101])


def test_interval_sign_and_brackets():
    motion = [(0,90,0,0),(250,110,230,270),(500,95,500,500)]
    board = [(0,90,0,0),(200,100,180,220),(530,100,530,530)]
    start,turn,finish = intervals(motion,board)
    assert start['gap_ms']==0 and turn['interval_delta_ms']==50
    assert turn['interval_bracket_ms']==[10,90]
    assert finish['interval_delta_ms']==-80
    assert finish['interval_bracket_ms']==[-120,-40]
    assert finish['gap_ms']==-30


def test_measured_intervals_reconcile_with_exact_published_clocks():
    report = json.loads((PROOF/'gap.json').read_bytes())
    local = json.loads((PROOF/'race04-audit.json').read_bytes())
    board = json.loads((PROOF/'boards.json').read_bytes())['538']['semi_pro_full_dry']
    rows = report['markers']
    assert [r['marker'] for r in rows] == ['Start',*(f'T{i}' for i in range(1,15)),'Finish']
    assert rows[-1]['motion_ms'] == local['native_lap_ms']
    assert rows[-1]['board_ms'] == board['lap_ms']
    assert sum(r['interval_delta_ms'] for r in rows) == report['lap_gap_ms'] == 7132
    for previous, current in zip(rows,rows[1:]):
        assert current['gap_ms'] == current['motion_ms']-current['board_ms']
        assert current['gap_ms']-previous['gap_ms'] == current['interval_delta_ms']
        lo,hi = current['interval_bracket_ms']
        assert lo <= current['interval_delta_ms'] <= hi

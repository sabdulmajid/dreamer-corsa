"""Check official clocks, applied-tick windows and signed turn interval arithmetic."""
from copy import deepcopy

import pytest

from scripts.limit.splits import BASELINE, LABELS, PROOF, ROOT, compare, portions, read, timed


def test_published_v4_splits_reconcile_with_both_timing_sources():
    run = read(BASELINE)
    audit, = read(ROOT/'evidence/distill/rise-audit.json')['episodes']
    board = read(PROOF/'gap.json')
    assert run['states_sha256'] == audit['files_sha256']['states.json']
    assert [m['marker'] for m in run['markers']] == LABELS
    assert run['lap_ms'] == audit['native_lap_ms'] == sum(run['sector_ms'])
    assert run['board_recorded_utc'] == board['board_recorded_utc']
    assert run['lap_pedals_pct'] == [7.58, 17.06]
    intervals = run['markers'][1:]
    assert sum(m['interval_ms'] for m in intervals) == run['lap_ms']
    assert sum(m['vs_board_ms'] for m in intervals) == run['gap_to_board_ms'] == 44666
    assert all(m['vs_v4_ms'] == 0 for m in intervals)
    for before, after, local in zip(board['markers'][:-1], board['markers'][1:], intervals, strict=True):
        assert local['interval_ms'] - local['vs_board_ms'] == after['board_ms'] - before['board_ms']
        assert local['board_kmh'] == after['board_kmh']


def test_signed_interval_changes_are_local_and_preserve_total():
    # Move one intermediate crossing by 100 ms and keep both line crossings fixed.
    base = read(BASELINE)
    candidate = deepcopy(base)
    candidate['markers'][2]['elapsed_ms'] += 100
    board = dict(read(PROOF/'gap.json'), lap_ms=base['board_lap_ms'], lap_pedals_pct=base['board_pedals_pct'])
    result = compare(candidate, base, board)
    assert result['largest_v4_losses_ms'] == {'T1 to T2': 100}
    assert result['largest_v4_gains_ms'] == {'T2 to T3': -100}
    assert sum(m['vs_v4_ms'] for m in result['markers'][1:]) == 0
    candidate['lap_ms'] += 1
    with pytest.raises(ValueError, match='clocks'):
        compare(candidate, base, board)
    candidate['markers'].pop()
    with pytest.raises(ValueError, match='markers'):
        compare(candidate, base, board)


def trace():
    # The 80 ms synthetic timed section begins 10 ms before observation 1.
    rows = []
    for i in range(4):
        commands = [dict(tick=t, throttle=.95, brake=.05) for t in range(i*20-19, i*20+1)] if i else []
        info = dict(teacher_enabled=False, teacher_recommendations_allowed=False,
                    native_ai_execution_enabled=False, ai_autopilot=False, human_input_enabled=False,
                    auto_recovery_enabled=False, controller_kind='external_agent', track_split='train',
                    track_id='rwanda_official_short', vehicle='lc26', native_run_id=1,
                    native_physics_time_ms=i*40, native_out_lap=(i == 0),
                    native_current_lap_ms=(i*40-30)%80, track_s_m=i, applied_controls_per_tick=commands)
        rows.append(dict(info=info, state=dict(tick=i*20, speed_mps=10)))
    return rows


def test_trim_run_up_and_post_finish_ticks():
    points, ticks = timed(trace(), 80)
    assert [x[0] for x in points] == [10, 50, 90]
    assert [x['tick'] for x in ticks] == list(range(16, 56))
    assert portions(ticks) == [100., 100.]
    with pytest.raises(ValueError, match='Missing'):
        portions([])


def test_missing_control_and_teacher_rejected():
    rows = trace()
    rows[1]['info']['applied_controls_per_tick'].pop()
    with pytest.raises(ValueError, match='tick'):
        timed(rows, 80)
    rows = trace()
    rows[2]['info']['teacher_enabled'] = True
    with pytest.raises(ValueError, match='driver'):
        timed(rows, 80)

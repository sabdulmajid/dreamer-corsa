"""Public verification must cover both successes and both collisions."""
import pytest
from scripts.transfer6.results import PUBLIC, read, verify


def test_records_match_freeze_and_results():
    runs=read(PUBLIC/'results.json')
    verify(runs)
    assert all(r['audit']['native_valid_lap']==(r['model']=='Road Edges') for r in runs)
    assert all(r['audit']['termination_reason']=='collision' for r in runs if r['model']=='Early Brake')


def test_missing_attempt_rejected():
    runs=read(PUBLIC/'results.json')
    with pytest.raises(ValueError,match='Missing trial'):
        verify(runs[1:])


def test_mismatched_engine_track_rejected():
    runs=read(PUBLIC/'results.json')
    runs[0]['video']['replay']['source_sha256']=runs[1]['audit']['state_log_sha256']
    with pytest.raises(ValueError,match='engine replay mismatch'):
        verify(runs)

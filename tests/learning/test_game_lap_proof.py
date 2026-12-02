import copy
import pytest
from corsa_env.game_lap import valid_native_lap
from corsa_learning.evaluate import valid_lap


def lap_info(reference=False):
    return {'environment': 'actual_librecorsa_drive_session_v1',
        'mode': 'native_reference' if reference else 'agent',
        'controller_kind': 'native_planner_reference' if reference else 'external_agent',
        'teacher_enabled': reference, 'ai_autopilot': False,
        'native_ai_execution_enabled': False, 'termination_reason': 'lap_complete',
        'lap_valid': True, 'native_last_lap_valid': True, 'lap_count': 1,
        'native_lap_count': 2, 'native_lap_count_at_reset': 1,
        'off_track_time_s': 0, 'wall_contact_time_s': 0,
        'native_last_lap_ms': 60000, 'native_sector_times_ms': [10000, 20000, 30000],
        'native_lap_summary': {'valid': True, 'autopilot': False,
            'lapTimeMs': 60000, 'sectorTimesMs': [10000, 20000, 30000]}}


@pytest.mark.parametrize('reference', [False, True])
def test_matching_native_lap_proof_passes_for_declared_controller(reference):
    info = lap_info(reference)
    assert valid_native_lap(info, reference=reference)
    assert not valid_native_lap(info, reference=not reference)


@pytest.mark.parametrize('reference', [False, True])
@pytest.mark.parametrize('mutation', [
    'sector_equality', 'sector_sum', 'native_lap_time', 'extra_native_lap',
    'fractional_native_lap', 'missing_native_lap', 'reported_lap_count',
    'off_track', 'contact', 'missing_contact', 'autopilot', 'invalid_native_lap',
])
def test_inconsistent_native_lap_proof_fails(reference, mutation):
    info = copy.deepcopy(lap_info(reference))
    if mutation == 'sector_equality':
        info['native_lap_summary']['sectorTimesMs'] = [20000, 10000, 30000]
    elif mutation == 'sector_sum':
        info['native_last_lap_ms'] = info['native_lap_summary']['lapTimeMs'] = 60003
    elif mutation == 'native_lap_time':
        info['native_last_lap_ms'] = 59999
    elif mutation == 'extra_native_lap':
        info['native_lap_count'] = 3
    elif mutation == 'fractional_native_lap':
        info['native_lap_count'] = 2.5
    elif mutation == 'missing_native_lap':
        info.pop('native_lap_count_at_reset')
    elif mutation == 'reported_lap_count':
        info['lap_count'] = 2
    elif mutation == 'off_track':
        info['off_track_time_s'] = .002
    elif mutation == 'contact':
        info['wall_contact_time_s'] = .002
    elif mutation == 'missing_contact':
        info.pop('wall_contact_time_s')
    elif mutation == 'autopilot':
        info['native_lap_summary']['autopilot'] = True
    else:
        info['native_last_lap_valid'] = False
    assert not valid_native_lap(info, reference=reference)


def test_native_sector_rounding_tolerance_matches_reference_contract():
    info = lap_info()
    info['native_last_lap_ms'] = info['native_lap_summary']['lapTimeMs'] = 60002
    assert valid_native_lap(info)


@pytest.mark.parametrize('observation', [None, {},
    {'is_last': False, 'is_terminal': False},
    {'is_last': True, 'is_terminal': False},
    {'is_last': False, 'is_terminal': True}])
def test_learned_lap_requires_a_terminal_last_observation(observation):
    assert not valid_lap(lap_info(), observation)


def test_learned_lap_requires_native_proof_and_terminal_observation():
    terminal = {'is_last': True, 'is_terminal': True}
    assert valid_lap(lap_info(), terminal)
    assert not valid_lap({**lap_info(), 'off_track_time_s': .002}, terminal)
    assert not valid_lap(lap_info(reference=True), terminal)

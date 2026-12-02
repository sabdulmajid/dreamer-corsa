import copy
import json
import pytest
from corsa_learning.common import validate_training_dataset
from corsa_env.game_lap import valid_native_lap


def native_pair():
    profile = {'environment': 'actual_librecorsa_drive_session_v1', 'camera': 'tv_pod'}
    source = {'simulator_commit': 'a' * 40}
    run = {'backend': 'game', 'actual_game_profile': profile, 'source': source,
        'training_source_segments': [{'environment': {'backend': 'game'}}]}
    data = {'schema_version': 2, 'environment': profile['environment'],
        'actual_game_profile': profile, 'provenance': source}
    return run, data


def test_native_dataset_contract_matches(tmp_path):
    run, data = native_pair()
    (tmp_path / 'dataset.json').write_text(json.dumps(data))
    assert validate_training_dataset(run, tmp_path) == data


@pytest.mark.parametrize('mutation', ['synthetic_checkpoint', 'synthetic_data', 'camera', 'source', 'history'])
def test_native_fitting_rejects_mixing_before_training(tmp_path, mutation):
    run, data = copy.deepcopy(native_pair())
    if mutation == 'synthetic_checkpoint':
        run['backend'] = 'sim'
    elif mutation == 'synthetic_data':
        data.pop('environment')
    elif mutation == 'camera':
        data['actual_game_profile'] = {'camera': 'cockpit'}
    elif mutation == 'source':
        data['provenance'] = {'simulator_commit': 'b' * 40}
    else:
        run['training_source_segments'][0]['environment']['backend'] = 'sim'
    (tmp_path / 'dataset.json').write_text(json.dumps(data))
    with pytest.raises(ValueError):
        validate_training_dataset(run, tmp_path)


def native_lap_info():
    return {'environment': 'actual_librecorsa_drive_session_v1', 'mode': 'agent',
        'controller_kind': 'external_agent', 'teacher_enabled': False,
        'ai_autopilot': False, 'native_ai_execution_enabled': False,
        'termination_reason': 'lap_complete', 'lap_valid': True,
        'lap_count': 1, 'off_track_time_s': 0, 'wall_contact_time_s': 0,
        'native_last_lap_ms': 60000,
        'native_last_lap_valid': True, 'native_lap_count': 1, 'native_lap_count_at_reset': 0,
        'native_sector_times_ms': [10000, 20000, 30000],
        'native_lap_summary': {'valid': True, 'autopilot': False, 'lapTimeMs': 60000,
            'sectorTimesMs': [10000, 20000, 30000]}}


def test_game_lap_requires_native_proof_and_external_actor():
    info = native_lap_info()
    assert valid_native_lap(info)
    for key, value in [('native_lap_summary', None), ('native_last_lap_valid', False),
            ('native_sector_times_ms', [0, 20000, 30000]), ('native_lap_count', 0),
            ('teacher_enabled', True), ('native_ai_execution_enabled', True)]:
        assert not valid_native_lap({**info, key: value})
    reference = {**info, 'mode': 'native_reference',
        'controller_kind': 'native_planner_reference', 'teacher_enabled': True}
    assert valid_native_lap(reference, reference=True)
    assert not valid_native_lap(reference)

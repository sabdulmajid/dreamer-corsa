"""Cross-check the five additional LC26 records using only the standard library."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROADS = {0: 'Arc Park', 1: 'Switchback', 9: 'North Loop', 19: 'South Loop'}


def read(key):
    return json.loads((ROOT / 'evidence' / key).read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def check_trace(trace, replay, outcome):
    n = trace['actions']
    check(0 < n and trace['native_ticks'] == 20 * n
          and abs(trace['simulation_seconds'] - n * .04) < 1e-6, 'Invalid timing')
    check(replay['all_recorded_outputs_exact'] and replay['replayed_observations'] == n+1
          and replay['selected_action_carry_matches'], 'Incomplete policy replay')
    comparison = replay['comparisons']['action']
    check(comparison['values'] == (n+1)*2 and comparison['exact_equal']
          and comparison['unequal_values'] == comparison['max_absolute_error'] == 0,
          'Mismatched controls')
    check(trace['current_fidelity_verified'] and trace['termination_reason'] == outcome,
          'Recorded outcome differs')
    clean = outcome == 'lap_complete'
    check(trace['native_valid_lap'] == clean, 'Lap validity mismatch')
    if clean:
        check(trace['native_lap_ms'] > 0 and trace['contact_s'] == trace['off_track_s'] == 0,
              'Invalid time or contact on clean lap')
    else:
        check(trace['native_lap_ms'] is None and
              (trace['contact_s'] > 0 if outcome == 'collision' else trace['off_track_s'] >= .4),
              'Missing failure measurements')
    length = trace['track_length_m']
    timed = trace['on_road_timed_m']
    check(0 <= timed <= length and abs(100*timed/length - trace['timed_pct']) < .001
          and abs(min(length, max(0, trace['on_road_from_reset_m'] - trace['approach_m'])) - timed) < .002,
          'Progress differs from timed distance')
    return n


def verify_roads(record):
    freeze = record['protocol']
    speed = read('speed/calibration.json')
    base = read('transfer/freeze.json')
    check(record['librecorsa_commit'] == read('transfer/plan.json')['simulation']['librecorsa']
          and record['decision_ms'] == 40 and record['camera'] == 'tv_pod'
          and record['vehicle'] == 'lc26', 'Unexpected car or game')
    check(freeze['checkpoint']['checkpoint_sha256'] == speed['checkpoint_sha256']
          and freeze['calibration_record'] == digest('evidence/speed/calibration.json')
          and freeze['training'] is False and freeze['policy_seed'] == freeze['environment_seed'] == 1
          and freeze['max_actions'] == 6500 and freeze['initial_speed_mps'] == 5
          and freeze['action_readout'] == 'mean', 'Wrong speed setting or start')
    for path, expected in {**base['source_sha256'], 'scripts/matrix8/roads.py':digest('scripts/matrix8/roads.py')}.items():
        check(freeze['source_sha256'][path] == expected, f'Incorrect recorded source {path}')
    expected = hashlib.sha256((json.dumps(freeze, indent=2)+'\n').encode()).hexdigest()
    attempts = record['attempts']
    check([a['layout_seed'] for a in attempts] == list(ROADS), 'Missing or duplicated circuits')
    total = 0
    for attempt in attempts:
        seed = attempt['layout_seed']
        a = attempt['audited']
        if seed in (0, 1):
            ref = read(f'variants/generated-pace-d-{seed}-audit.json')
        else:
            previous = next(r for r in read('transfer/results.json') if r['seed'] == seed)
            ref = previous['audit']
            check(attempt['bundle_sha256'] == previous['bundle_sha256']
                  and a['native_video_frames_verified'] == a['actions']+1, 'Video or game differs')
        check(attempt['circuit'] == ROADS[seed] and a['track_id'] == ref['track_id']
              and a['track_sha256'] == ref['track_sha256'] and a['split'] == ref['split']
              and a['frozen_protocol_sha256'] == expected and not a['teacher_enabled']
              and a['checkpoint_sha256'] == speed['checkpoint_sha256'] and a['zero_rewards']
              and a['seed'] == 1 and a['action_readout'] == 'mean', 'Layout, inputs or actor differ')
        total += check_trace(a, attempt['replay'], 'collision')
    return total


def verify_rise(record):
    original = read('transfer/freeze.json')
    plan = read('transfer/plan.json')['simulation']
    camera = record['launcher']
    trace = record['audited']
    check(record['source']['simulator_commit'] == plan['librecorsa']
          and record['vehicle'] == 'lc26' and record['camera'] == 'tv_pod'
          and record['decision_ms'] == 40 and record['initial_speed_mps'] == 5
          and not record['teacher_enabled'], 'Different game or unauthorized inputs')
    check(camera['calibration_sha256'] == original['calibration_sha256']
          and camera['camera_sha256'] == original['source_sha256']['scripts/transfer6/camera.py']
          and camera['launcher_sha256'] == digest('scripts/matrix8/rise.py')
          and camera['checkpoint_sha256'] == original['checkpoint']['checkpoint_sha256'],
          'Different road-edge driver')
    check(camera['track'] == trace['track_id'] == 'rwanda_official_short'
          and camera['seed'] == 1 and camera['max_steps'] == 9000
          and not camera['smoke'] and not camera['training']
          and camera['action_readout'] == 'mean'
          and trace['native_video_frames_verified'] == trace['policy_rgb_hashes_verified']
          == trace['actions'] + 1 and not trace['crossed_start'], 'Different RISE trial')
    return check_trace(trace, record['replay'], 'off_track')


if __name__ == '__main__':
    total = verify_roads(read('matrix8/roads.json')) + verify_rise(read('matrix8/rise.json'))
    print(f'Checked five additional records, {total} applied commands and {20*total} ticks.')

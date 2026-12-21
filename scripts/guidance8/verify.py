"""Check the frozen camera rule and public summaries with the Python standard library."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'evidence/guidance8'
PLAN_SHA256 = '4d3c25c45c81faa42e234646c20d7b5e37cbad8ba4ccfa7a69de59318047fa56'
FAST_SHA256 = '9fb18037b5d76086447e38e1cfa8c92a87e8280df1326621a178cc39058156ee'
ROADS = ('rise', 'arc-park', 'switchback', 'north', 'south')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(valid, message):
    if not valid:
        raise ValueError(message)


def protocol(path, expected_digest):
    check(digest(path) == expected_digest, 'Changed camera protocol')
    plan = read(path)
    for name, expected in plan['files_sha256'].items():
        check(digest(ROOT / name) == expected, f'Changed source or report {name}')
    return plan


def development():
    plan = protocol(HERE / 'plan.json', PLAN_SHA256)
    report = read(HERE / 'development.json')
    check(report['weights_sha256'] == plan['weights_sha256']
          and report['gate_sha256'] == digest(ROOT / 'scripts/guidance8/camera.py')
          and report['check_sha256'] == digest(ROOT / 'scripts/guidance8/development.py')
          and report['calibration_sha256'] == digest(ROOT / 'evidence/transfer/calibration.json'),
          'Different policy, code or calibration')
    records = report['records']
    check(list(records) == plan['development_sources'], 'Different training recordings')
    frames = decisions = 0
    for name, r in records.items():
        count = r['camera_frames'] + r['edge_frames']
        edges = name.startswith(('arc-park', 'switchback'))
        check(r['switches'] == 0 and r['edge_frames' if edges else 'camera_frames'] == count,
              'Unexpected camera selection in training recordings')
        check((r['initial'] >= .90 and r['filtered_min'] > .40) if edges else r['filtered_max'] < .90,
              'Unexpected filtered pixel scores')
        frames += count
        if name in ROADS[:3]:
            check(count == r['cpu_decisions'] and r['max_cpu_delta'] == 0, 'CPU comparison failed')
            decisions += count
    check(frames == 20419 and decisions == 7617, 'Incomplete development data')
    return plan


def controls(directory):
    """Retain hashes only. Check each locally saved steering and pedal command."""
    result = read(directory / 'result.json')
    path = directory / 'controls.jsonl'
    commands = hashlib.sha256()
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    check(len(rows) == result['actions'], 'Control count differs')
    for i, record in enumerate(rows):
        steering, pedal = record['steer'], record['pedal']
        check(record['step'] == i and -1 <= steering <= 1 and -1 <= pedal <= 1
              and math.isfinite(record['speed_kmh']), 'Invalid command or speed')
        commands.update(struct.pack('<ff', steering, pedal))
    return dict(result=result, result_sha256=digest(directory / 'result.json'),
                controls_sha256=digest(path), applied_sha256=commands.hexdigest())


def verify(record, *, fast=False):
    check(record['plan_sha256'] == (FAST_SHA256 if fast else PLAN_SHA256)
          and list(record['attempts']) == list(ROADS),
          'Different protocol or missing trial')
    plan = development()
    checkpoint = read(HERE.parent / 'speed/calibration.json')['checkpoint_sha256']
    if fast:
        repeat = protocol(HERE / 'fast/plan.json', FAST_SHA256)
        checkpoint = read(HERE.parent / 'speed8/rise108/results.json')['checkpoint_sha256']
        speed = read(HERE.parent / 'speed8/calibrations.json')['runs']['rise108']
        pace = read(HERE.parent / 'matrix8/pace/freeze.json')
        check(repeat['checkpoint_sha256'] == checkpoint and repeat['camera_speed_multiplier'] == 1.08
              and record['profile'].get('speed_weights_sha256') == speed['speed_weights_sha256']
              and repeat['edge_calibration_sha256'] == pace['calibration_sha256']
              and repeat['edge_cruise_mps'] == 31.85
              and all(repeat[k] == plan[k] for k in ('weights_sha256', 'archive_sha256')),
              'Changed speed settings or assets')
        plan = repeat
    transfer = HERE.parent / 'transfer'
    game = read(transfer / 'plan.json')['simulation']['librecorsa']
    profile = record['profile']
    check(profile['rise_split'] == 'train' and profile['rise_track_sha256'] == read(
              HERE.parent / 'matrix8/rise.json')['track_sha256']
          and profile['checkpoint_sha256'] == checkpoint
          and profile['vehicle'] == 'LC26' and profile['camera'] == 'tv_pod'
          and profile['control_hz'] == 25 and profile['physics_hz'] == 500
          and profile['action_readout'] == 'mean' and not profile['teacher_enabled'],
          'Different track, checkpoint or control profile')
    reference = {name: read(transfer / f'{name}-audit.json') for name in ROADS[1:3]}
    for item in read(transfer / 'results.json'):
        if item['model'] == 'Road Edges':
            reference[{9: 'north', 19: 'south'}[item['seed']]] = item['audit']
    actions = clean = 0
    for name, trial in record['attempts'].items():
        row = trial['result']
        encoded = (json.dumps(row, indent=2, allow_nan=False) + '\n').encode()
        check(hashlib.sha256(encoded).hexdigest() == trial['result_sha256'], 'Changed game result')
        check(row['driver'] == plan['driver'] and row['weights_sha256'] == plan['weights_sha256']
              and row['game_commit'] == game, 'Incorrect driver, weights or game')
        n, stats = row['actions'], row['guidance']
        rise = name == 'rise'
        check(n > 0 and stats['camera_frames'] + stats['edge_frames'] == n + int(not rise),
              'Camera count does not cover the full episode')
        check(all(type(count) is int and count >= 0 for count in stats.values())
              and stats['switches'] == 0 and stats['edge_frames' if rise else 'camera_frames'] == 0,
              'Camera selections differ from the reported constant choice')
        if rise:
            check(row['track'] == 'rwanda_official_short' and row['device'] == 'cpu'
                  and row['seed'] == 1 and row['step_limit'] == 9000, 'Incorrect RISE session')
            ticks, seconds = row['ticks'], row['sim_seconds']
            success, time, reason = row['clean_lap'], row['lap_ms'], row['reason']
        else:
            ref = reference[name]
            check(all(ref[k] == row[k] for k in ('track_id', 'track_sha256', 'split',
                                                  'track_length_m', 'approach_m'))
                  and row['road'] == name and row['current_fidelity_verified']
                  and row['environment_seed'] == row['policy_seed'] == 1
                  and not row['teacher_enabled'] and row['archive_sha256'] == plan['archive_sha256'],
                  'Different generated circuit or session')
            ticks, seconds = row['native_ticks'], row['simulation_seconds']
            success, time, reason = row['native_valid_lap'], row['native_lap_ms'], row['termination_reason']
            if success:
                check(row['timed_pct'] == 100 and row['crossed_start']
                      and row['first_failure_tick'] is None, 'Incomplete generated circuit')
        check(ticks == 20*n and abs(seconds - .04*n) < 1e-6, 'Control timing differs')
        check(success == (reason == 'lap_complete') and
              (0 < time < 1000*seconds and row['contact_s'] == row['off_track_s'] == 0
               if success else time is None), 'Inconsistent lap time')
        clean += int(success)
        actions += n
    return clean, actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fast', action='store_true', help='Check the faster development repeats')
    parser.add_argument('--runs', type=Path, nargs=5,
                        help='Also check the five original local run directories in table order')
    args = parser.parse_args()
    record = read(HERE / ('fast/results.json' if args.fast else 'results.json'))
    clean, actions = verify(record, fast=args.fast)
    if args.runs:
        for name, directory in zip(ROADS, args.runs, strict=True):
            check(controls(directory) == record['attempts'][name], f'{name} run differs')
    print(f'Checked the camera rule and training report. Found {clean}/5 clean laps and '
          f'{actions:,} applied controls in the public summaries.')


if __name__ == '__main__':
    main()

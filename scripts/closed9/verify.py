"""Check the matched drives and recompute every score without starting the game."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from math import isclose
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'evidence/closed9'
PLAN = HERE / 'plan.json'
REPORT = HERE / 'results.json'
REPLAY = ROOT / 'evidence/memory9/replay.json'
SOURCE = 'd654cf8fada396564b7766869ffd6792ffdea97e'
# The game records approach and progress in metres. Both round to the nearest mm.
META = ('track_id', 'track_sha256', 'track_length_m', 'approach_m', 'split')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def tracks():
    folder = ROOT / 'evidence/transfer'
    sources = {road: read(folder / f'{road}-audit.json') for road in ('arc-park', 'switchback')}
    for row in read(folder / 'results.json'):
        sources[row['circuit'].split()[0].lower()] = row['audit']
    sources['rise'] = dict(track_id='rwanda_official_short', split='train',
                           track_length_m=5340, approach_m=199.983,
                           track_sha256=read(ROOT / 'evidence/guidance8/results.json')
                           ['profile']['rise_track_sha256'])
    return {name: {k: source[k] for k in META} for name, source in sources.items()}


def profile():
    return dict(source_commit=SOURCE, plan_sha256=digest(PLAN), replay_sha256=digest(REPLAY),
                driver_sha256=digest(ROOT / 'scripts/closed9/drive.py'),
                policy_sha256=digest(ROOT / 'scripts/memory9/policy.py'),
                game_commit=read(PLAN)['game_commit'], tracks=tracks(),
                observation='64x64 TV pod RGB, speed, yaw rate, episode flags',
                control='mean steering and signed pedal', teacher_enabled=False,
                external_steering_guide=False, video_retained=False,
                game_setup=dict(assistPreset='semi_pro', autoGearbox=True, autoClutch=True,
                                autoOvertake=False, gamepadAssistEnabled=False, realism='full'),
                renderer='Apple, ANGLE Metal Renderer: Apple M2, Unspecified Version')


def validate(row, route, plan):
    count = row['actions']
    check(type(count) is int and 0 < count <= plan['max_steps'], 'Action count')
    check(count * plan['physics_hz'] == row['native_ticks'] * plan['control_hz']
          and isclose(row['simulation_seconds'], count / plan['control_hz'], abs_tol=1e-6), 'Clock')
    check(row['current_fidelity_verified'] is True and row['legacy_sky_profile'] is False,
          'Invalid render profile')
    check(row['smoke'] is False and type(row['crossed_start']) is bool, 'Smoke or missing start flag')
    check(re.fullmatch('[0-9a-f]{64}', row['trace_sha256']), 'Trace hash')
    length = route['track_length_m']
    distance = max(0, min(length, row['on_road_from_reset_m'] - route['approach_m']))
    if not row['crossed_start']:
        distance = 0
    check(abs(row['on_road_timed_m'] - distance) <= .00151
          and abs(row['timed_pct'] - 100 * distance / length) <= .0006
          and 0 <= row['timed_pct'] <= 100, 'Progress or approach changed')
    reason = row['termination_reason']
    valid = reason == 'lap_complete'
    check(row['native_valid_lap'] is valid, 'Finish flag')
    check(0 <= row['off_track_s'] <= row['simulation_seconds'] + .001
          and 0 <= row['contact_s'] <= row['simulation_seconds'] + .001, 'Contact duration')
    tick = row['first_failure_tick']
    if valid:
        check(row['contact_s'] == row['off_track_s'] == 0 and tick is None, 'Unclean lap')
        check(row['crossed_start'] and row['timed_pct'] >= 99.9 and
              0 < row['native_lap_ms'] <= row['simulation_seconds'] * 1000, 'Invalid lap')
    else:
        check(row['native_lap_ms'] is None, 'No time for a failed attempt')
        if reason in ('off_track', 'collision', 'stalled'):
            check(type(tick) is int and row['native_ticks'] - 20 < tick <= row['native_ticks'],
                  'Failure tick')
        else:
            check((reason == 'time_limit' and count == plan['max_steps'])
                  or reason == 'invalid_lap_complete', 'Unknown or early stop')


def score(rows, weights, routes, plan):
    arms, seeds, roads = plan['arms'], plan['fit_seeds'], plan['roads']
    expected = {(a, s, r) for a in arms for s in seeds for r in roads}
    by_key = {}
    for row in rows:
        key = arm, seed, road = row['arm'], row['fit_seed'], row['road']
        check(key in expected, 'Duplicate or unknown attempt')
        expected.remove(key)
        check(row['weights_sha256'] == weights[f'{arm}-{seed}'], 'Wrong fit')
        validate(row, routes[road], plan)
        by_key[key] = row
    check(not expected, 'Incomplete test matrix')
    check(len(set(row['trace_sha256'] for row in rows)) == len(rows), 'Duplicate trace')

    def summary(subset):
        return dict(attempts=len(subset), valid=sum(r['native_valid_lap'] for r in subset),
                    mean_timed_pct=round(mean(r['timed_pct'] for r in subset), 3),
                    outcomes=dict(Counter(r['termination_reason'] for r in subset)))

    def delta(other):
        values = [by_key['full', s, r]['timed_pct'] - by_key[other, s, r]['timed_pct']
                  for s in seeds for r in roads]
        return dict(mean_points=round(mean(values), 3), farther=sum(d > 0 for d in values),
                    tied=sum(d == 0 for d in values), shorter=sum(d < 0 for d in values))

    return dict(by_arm={a: summary([r for r in rows if r['arm'] == a]) for a in arms},
                by_road={r: {a: summary([by_key[a, s, r] for s in seeds]) for a in arms} for r in roads},
                full_minus={a: delta(a) for a in ('reset', 'road')})


def audit_local(folder, details):
    """Verify game records and action alignment again before publishing summaries."""
    import numpy as np
    from corsa_env.game_lap import valid_native_lap
    from scripts.distill.audit_transfer import measure
    from scripts.evidence.audit_game import audit_records
    row = read(folder / 'result.json')
    trace = folder / 'trace.jsonl.gz'
    with gzip.open(trace, 'rt') as file:
        records = [json.loads(line) for line in file]
    actions = np.array([r.pop('action') for r in records], np.float32)
    proof = {**audit_records(records, actions), **measure(records)}
    check(all(row[k] == v for k, v in proof.items()), 'Trace mismatch')
    check(bool(valid_native_lap(records[-1]['info'])) == row['native_valid_lap'], 'Invalid lap')
    setup = records[0]['info']['fidelity']['driving_setup']
    check(all(setup[k] == v for k, v in details['game_setup'].items()), 'Wrong game setup')
    for r in records:
        i = r['info']
        check(i['mode'] == 'agent' and i['seed'] == 1 and i['initial_speed_mps'] == 5
              and i['max_steps'] == 6500 and not i['teacher_enabled'] and not i['ai_autopilot']
              and not i['teacher_recommendations_allowed'], 'Wrong controller or start')
    route = details['tracks'][row['road']]
    for k in ('driver_sha256', 'policy_sha256', 'plan_sha256', 'renderer'):
        check(row.pop(k) == details[k], f'Mismatched {k}')
    for k in META[:-1]:
        check(row.pop(k) == route[k], f'Mismatched {k}')
    if not row['native_valid_lap']:
        check(row['native_lap_ms'] is None, 'Check the clock of an invalid attempt')
    return dict(**row, trace_sha256=digest(trace))


def verify(local=None, publish=False):
    details = profile()
    plan, weights = read(PLAN), read(REPLAY)['weights_sha256']
    if local:
        rows = [audit_local(p.parent, details) for p in sorted(local.glob('*/result.json'))]
    else:
        rows = read(REPORT)['attempts']
    scores = score(rows, weights, details['tracks'], plan)
    report = dict(profile=details, attempts=rows, scores=scores)
    if publish:
        check(local is not None, 'Audit local traces first')
        with REPORT.open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
    check(report == read(REPORT), 'Published report does not match the checks')
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', type=Path, help='Optional original trace folder')
    parser.add_argument('--publish', action='store_true', help='Create a new report from the traces')
    args = parser.parse_args()
    for name, scores in verify(args.local, args.publish)['by_arm'].items():
        print(name, scores)

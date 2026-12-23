"""Verify the full live RISE comparison. Public checks use the standard library."""
import argparse
from collections import Counter
import gzip
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean, median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.closed9.verify import ROOT, check, digest, tracks, validate

HERE = ROOT / 'evidence/robust10'
REPORT = HERE / 'results.json'
PLAN = HERE / 'plan.json'
FREEZE = HERE / 'freeze.json'
ARMS = ('original', 'fallback', 'robust', 'memory')
SEEDS = (367, 368, 369)
CASES = tuple(range(1, 11))
KINDS = {'black', 'stuck', 'blur', 'band'}
TRACK = tracks()['rise']


def read(path):
    def unique(items):
        obj = dict(items)
        check(len(items) == len(obj), 'Duplicate JSON key')
        return obj

    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    json.dumps(data, allow_nan=False)
    return data


def count(value, maximum):
    return type(value) is int and 0 <= value <= maximum


def schedules(plan):
    check(plan['arms'] == list(ARMS) and plan['fit_seeds'] == list(SEEDS), 'Driver matrix')
    check(plan['track_sha256'] == TRACK['track_sha256'] and plan['environment_seed'] == 1
          and plan['policy_seed'] == 1 and plan['physics_hz'] == 500
          and plan['control_hz'] == 25 and plan['max_steps'] == 6500, 'Game settings')
    events = {item['case']: item['events'] for item in plan['cases']}
    check(len(plan['cases']) == len(events) == 11 and set(events) == {0, *CASES}
          and events[0] == [], 'Expected a clean control and ten fault schedules')
    for case in CASES:
        seq = events[case]
        check({e['steps'] for e in seq} == {2 ** ((case+1)//2)}, 'Changed outage duration')
        check(len(seq) == 4 and {e['kind'] for e in seq} == KINDS, 'Missing camera fault')
        end = 1
        for e in seq:
            check(type(e['start']) is int and e['start'] >= end and type(e['steps']) is int
                  and e['steps'] in (2, 4, 8, 16, 32), 'Invalid or overlapping camera faults')
            end = e['start'] + e['steps']
            check(end <= plan['max_steps'], 'Outage beyond time limit')
    return events


def verify_freeze(plan, freeze):
    check(freeze['plan_sha256'] == digest(PLAN), 'Protocol changed')
    check(re.fullmatch('[0-9a-f]{40}', freeze['source_commit']), 'Missing source commit')
    check(freeze['game_commit'] == plan['game_commit'] ==
          read(ROOT / 'evidence/closed9/plan.json')['game_commit'], 'Game version')
    data = read(ROOT / 'evidence/memory9/replay.json')
    base = data['weights_sha256']
    check(freeze['weights_sha256'] == {str(s): base[f'full-{s}'] for s in SEEDS}, 'Base fits')
    check(re.fullmatch('[0-9a-f]{64}', freeze['model_sha256']), 'Model digest')
    training = HERE / 'training.json'
    check(digest(training) == freeze['training_sha256'], 'Training report changed')
    fit = read(training)
    check(fit['motion_sha256'] == data['motion'] and data['probe_sha256'] not in data['motion']
          and fit['base_sha256'] == base['full-367'], 'Training inputs')
    check(fit['weights_sha256'] == freeze['model_sha256']
          and fit['fit_sha256'] == freeze['files_sha256']['scripts/robust10/fit.py']
          and fit['model_sha256'] == freeze['files_sha256']['scripts/robust10/model.py'],
          'Training source or weights')
    check(freeze['files_sha256'], 'No source files')
    for name, expected in freeze['files_sha256'].items():
        path = (ROOT / name).resolve()
        check(path.is_relative_to(ROOT) and digest(path) == expected, f'Changed file {name}')


def reached(events, actions):
    """A failure can cut an outage short. The final observation has no applied command."""
    return [dict(start=e['start'], kind=e['kind'], steps=min(e['steps'], actions-e['start']))
            for e in events if e['start'] < actions]


def check_attempt(r, plan, freeze, events):
    key = r['arm'], r['fit_seed'], r['case']
    check(type(key[1]) is int and type(key[2]) is int, 'Invalid trial key')
    check(r['source_commit'] == freeze['source_commit'] and r['plan_sha256'] == freeze['plan_sha256'],
          'Trial source or plan')
    expected = freeze['model_sha256'] if r['arm'] in ('robust', 'memory') else None
    check(r['weights_sha256'] == freeze['weights_sha256'][str(r['fit_seed'])]
          and r['model_sha256'] == expected, 'Trial checkpoint')
    for name in ('environment_seed', 'policy_seed'):
        check(type(r[name]) is int and r[name] == plan[name], f'Changed {name}')
    check(all(r[k] == v for k, v in TRACK.items() if k != 'split'), 'Track or approach')
    check(r['renderer'] and not re.search('swiftshader|llvmpipe|software', r['renderer'], re.I),
          'Unexpected renderer')
    validate(r, TRACK, plan)
    sectors = r['sector_ms']
    if r['native_valid_lap']:
        check(len(sectors) == 3 and all(type(s) in (int, float) and isfinite(s) and s > 0
                                        for s in sectors)
              and abs(sum(sectors) - r['native_lap_ms']) <= 2, 'Sector timing')
    else:
        check(sectors is None, 'Sectors on invalid lap')
    actual = r['events']
    expected = reached(events, r['actions'])
    check(len(actual) == len(expected), 'Missing or extra outage')
    for e, scheduled in zip(actual, expected, strict=True):
        check(count(e['detected'], scheduled['steps']) and e == dict(scheduled, detected=e['detected']),
              'Fault timing or detections')
    steps = sum(e['steps'] for e in expected)
    check(count(r['fault_steps'], r['actions']) and r['fault_steps'] == steps
          and count(r['detected_fault_steps'], steps)
          and r['detected_fault_steps'] == sum(e['detected'] for e in actual)
          and count(r['detected_clean_steps'], r['actions']-steps), 'Fault totals')


def median_or_none(values):
    return round(median(values), 4) if values else None


def compare(pairs):
    """First row in each pair is the candidate. Speed is conditional on two valid laps."""
    both = [(x['native_lap_ms'], y['native_lap_ms']) for x, y in pairs
            if x['native_valid_lap'] and y['native_valid_lap']]
    a = sum(x['native_valid_lap'] for x, _ in pairs)
    b = sum(y['native_valid_lap'] for _, y in pairs)
    return dict(pairs=len(pairs), both_valid=len(both), candidate_only=a-len(both),
                reference_only=b-len(both), neither=len(pairs)-a-b+len(both),
                finish_difference=a-b,
                candidate_faster=sum(x < y for x, y in both),
                reference_faster=sum(x > y for x, y in both),
                median_delta_ms=median_or_none([x-y for x, y in both]),
                median_delta_pct=median_or_none([100*(x-y)/y for x, y in both]))


def summary(rows):
    return dict(attempts=len(rows), valid=sum(r['native_valid_lap'] for r in rows),
                outcomes=dict(Counter(r['termination_reason'] for r in rows)),
                mean_timed_pct=round(mean(r['timed_pct'] for r in rows), 4),
                median_valid_ms=median_or_none([r['native_lap_ms'] for r in rows if r['native_valid_lap']]),
                reached_events=sum(len(r['events']) for r in rows),
                fault_steps=sum(r['fault_steps'] for r in rows),
                detected_fault_steps=sum(r['detected_fault_steps'] for r in rows),
                clean_steps=sum(r['actions']-r['fault_steps'] for r in rows),
                detected_clean_steps=sum(r['detected_clean_steps'] for r in rows))


def device(renderer):
    # Record exact driver versions. Compare the physical GPU model within each pair.
    gpu = re.search(r'\bRTX \d{4}(?: Ti)?\b', renderer)
    return gpu.group() if gpu else renderer


def score(rows, plan, freeze):
    timings = schedules(plan)
    expected = {(a, s, c) for a in ARMS for s in SEEDS for c in timings}
    by_key = {}
    for r in rows:
        key = r['arm'], r['fit_seed'], r['case']
        check(key in expected, f'Duplicate or unexpected trial {key}')
        expected.remove(key)
        check_attempt(r, plan, freeze, timings[key[2]])
        by_key[key] = r
    check(not expected, f'Missing {len(expected)} trials')
    for s in SEEDS:
        for c in timings:
            check(len({device(by_key[a, s, c]['renderer']) for a in ARMS}) == 1,
                  f'Unmatched hardware for seed {s}, case {c}')

    def arm_scores(a):
        clean = [by_key[a, s, 0] for s in SEEDS]
        faults = [by_key[a, s, c] for s in SEEDS for c in CASES]
        return dict(clean=summary(clean), faults=summary(faults),
                    clean_vs_original=compare([(r, by_key['original', r['fit_seed'], 0]) for r in clean]),
                    faults_vs_clean=compare([(r, by_key[a, r['fit_seed'], 0]) for r in faults]),
                    valid_by_fit={str(s): sum(by_key[a, s, c]['native_valid_lap'] for c in CASES)
                                  for s in SEEDS},
                    valid_by_case={str(c): sum(by_key[a, s, c]['native_valid_lap'] for s in SEEDS)
                                   for c in CASES})

    def opponents(a):
        return compare([(by_key['memory', s, c], by_key[a, s, c]) for s in SEEDS for c in CASES])

    paired = {a: opponents(a) for a in ARMS if a != 'memory'}
    delta = paired['fallback']['finish_difference']
    return dict(by_arm={a: arm_scores(a) for a in ARMS}, memory_vs=paired,
                more_finishes='memory' if delta > 0 else 'fallback' if delta < 0 else 'tie',
                renderers=dict(Counter(r['renderer'] for r in rows)),
                applied_commands=sum(r['actions'] for r in rows))


def audit_trace(path, row, plan, events):
    """Recompute the evidence from a private, compressed state and control log."""
    import numpy as np
    from corsa_env.game_lap import valid_native_lap
    from scripts.distill.audit_transfer import measure
    from scripts.evidence.audit_game import audit_records

    check(digest(path) == row['trace_sha256'], f'Wrong trace for {path.parent.name}')
    with gzip.open(path, 'rt') as stream:
        records = [json.loads(line) for line in stream]
    check(len(records) == row['actions'] + 1, 'Trace length')
    commands = np.asarray([r.pop('action') for r in records], np.float32)
    check(np.all(np.abs(commands) <= 1.) and not commands[-1].any(), 'Range or terminal command')
    proof = {**audit_records(records, commands), **measure(records)}
    final = records[-1]['info']
    check(valid_native_lap(final) == proof['native_valid_lap'], 'Native finish mismatch')
    if not proof['native_valid_lap']:
        proof['native_lap_ms'] = None
    proof['sector_ms'] = final['native_sector_times_ms'] if proof['native_valid_lap'] else None
    check(all(row[k] == v for k, v in proof.items()), 'Trace result mismatch')
    expected = reached(events, len(records)-1)
    for e in expected:
        e['detected'] = 0
    windows = {i: e for e in expected for i in range(e['start'], e['start'] + e['steps'])}
    false_alarms = 0
    for i, record in enumerate(records):
        info = record['info']
        check(info['seed'] == plan['environment_seed'] and info['max_steps'] == plan['max_steps']
              and info['initial_speed_mps'] == plan['initial_speed_mps']
              and info['fidelity']['webgl_renderer'] == row['renderer'], 'Wrong game setup')
        check(type(record['bad']) is bool and record['fault'] == windows.get(i, {}).get('kind'),
              'Fault labels differ from scheduled commands')
        if row['arm'] == 'fallback' and record['bad']:
            check(commands[i, 1] <= 0, 'Positive throttle during fallback')
        if i in windows:
            windows[i]['detected'] += int(record['bad'])
        elif record['bad']:
            check(i < row['actions'], 'Detector flag on terminal observation')
            false_alarms += 1
    check(expected == row['events'] and false_alarms == row['detected_clean_steps'], 'Detector trace')


def key(row):
    return row['fit_seed'], row['case'], row['arm']


def verify(publish=None, traces=None):
    plan, freeze = read(PLAN), read(FREEZE)
    verify_freeze(plan, freeze)
    if publish:
        attempts = [read(p) for p in publish.rglob('result.json')]
    else:
        attempts = read(REPORT)['attempts']
    attempts.sort(key=key)
    scores = score(attempts, plan, freeze)
    if traces:
        timings = schedules(plan)
        pending = {key(r): r for r in attempts}
        for path in traces.rglob('trace.jsonl.gz'):
            row = read(path.with_name('result.json'))
            check(pending.pop(key(row), None) == row, 'Duplicate or unmatched trace summary')
            audit_trace(path, row, plan, timings[row['case']])
        check(not pending, f'Missing {len(pending)} traces')
    profile = dict(freeze_sha256=digest(FREEZE), plan_sha256=digest(PLAN),
                   source_commit=freeze['source_commit'], game_commit=plan['game_commit'],
                   track=TRACK, control='mean steering and signed pedal, with the declared fallback cap',
                   observation=plan['inputs'], teacher_enabled=False, video_retained=False,
                   game_setup=dict(assistPreset='semi_pro', autoGearbox=True, autoClutch=True,
                                   autoOvertake=False, gamepadAssistEnabled=False, realism='full'))
    report = dict(profile=profile, attempts=attempts, scores=scores)
    if publish:
        with REPORT.open('x') as stream:
            json.dump(report, stream, allow_nan=False, indent=2)
            stream.write('\n')
    check(report == read(REPORT), 'Published live scores or metadata differ')
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', type=Path, help='Create a report from the complete result tree')
    parser.add_argument('--traces', type=Path, help='Also check private game traces in this directory')
    args = parser.parse_args()
    result = verify(args.publish, args.traces)
    for arm, data in result['by_arm'].items():
        print(arm, 'clean', data['clean']['valid'], '/ 3, faults', data['faults']['valid'], '/ 30')
    print('Memory vs fallback', result['memory_vs']['fallback'])
    print('More clean finishes under faults:', result['more_finishes'])

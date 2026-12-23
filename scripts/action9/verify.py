"""Validate every measured pair, then rebuild the public report without ML libraries."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'evidence/action9'
PROTOCOL_SHA = '64fef6c875213c07c2e7550fe5cf419a80a60d37f4cf8879cca894945803d03c'
METHODS = ('zero', 'motion', 'augmented', 'revised', 'decoder')
HORIZONS = (8, 16, 32)


def read(path):
    return json.loads((ROOT / path).read_bytes())


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def check(ok, label):
    if not ok:
        raise ValueError(label)


def validate_pair(row, plan):
    length = plan['future_steps']
    for failure in (row['failure'], row['control_failure']):
        if failure is not None:
            check(failure['reason'] in ('invalid_progress', 'offtrack', 'contact')
                  and 1 <= failure['step'] <= plan['future_steps'],
                  'Invalid branch failure')
            length = min(length, failure['step'] - 1)
    if row['rejection']:
        why = row['rejection']
        discrepancy = (why['max_speed_error_mps'], why['max_yaw_error_rad_s'])
        check(0 <= why['decision'] <= row['origin'] + plan['future_steps']
              and all(math.isfinite(x) and x >= 0 for x in discrepancy)
              and max(discrepancy) > 1e-5, 'Invalid replay rejection')
        length = 0
    pulse = row['pedal_delta']
    check(len(pulse) == plan['pulse_steps'] and row['offset'] in plan['offsets']
          and all(0 <= x/row['offset'] <= 1.000001 for x in pulse), 'Invalid pedal change')
    # A clipped float32 command can be within one rounding unit of a full shift.
    missing = [abs(row['offset']) - abs(x) for x in pulse]
    check(sum(x > 1e-7 for x in missing) <= row['clipped'] <= sum(x > 0 for x in missing),
          'Invalid clipping count')
    for key in ('physics', *METHODS[1:]):
        draws = [row[key]] if key == 'physics' else row[key]
        check(len(draws) == (1 if key in ('physics', 'motion') else len(plan['seeds'])),
              'Wrong number of draws')
        for draw in draws:
            check(len(draw) == length and all(len(point) == 2 and
                  all(math.isfinite(x) for x in point) for point in draw), 'Invalid effect curve')


def validate(data):
    plan = read('scripts/action9/protocol.json')
    check(digest('scripts/action9/protocol.json') == data['protocol_sha256'] == PROTOCOL_SHA,
          'Protocol changed')
    head, revised = read('evidence/limit/motion.json'), read('evidence/forecast8/response.json')
    check(head['world_sha256'] == revised['world_sha256'] ==
          read('evidence/distill/probe.json')['after']['checkpoint_sha256']
          and head['seeds'] == revised['seeds'] == plan['seeds']
          and head['training'] == revised['fit_archives'] ==
          [a['sha256'] for a in read('evidence/pace/high-speed-data.json')['episodes'][1:]],
          'Model or training split changed')
    seen = set(head['training'])
    audits = plan['audits_under_evidence']
    check(data['drives'].keys() == audits.keys(), 'Missing drive')
    for name, folder in audits.items():
        audit = read(f'evidence/{folder}/audit.json')
        source, = audit['episodes']
        drive = data['drives'][name]
        check(audit['executed_app_commit'] == plan['game_commit']
              and source['track_id'] == plan['track'] and audit['trace_integrity_passed']
              and drive['seed'] == 1
              and 0 <= drive['max_speed_error_mps'] <= 1e-5
              and 0 <= drive['max_yaw_error_rad_s'] <= 1e-5, 'Replay mismatch')
        files = drive['files']
        check(files == {k: source['files_sha256'][k] for k in ('states.json', 'trajectory.npz')}
              and not seen.intersection(files.values()), 'Wrong or repeated recording')
        seen.update(files.values())
        pairs = drive['pairs']
        expected = {((2*k+1)*source['actions']//16, s)
                    for k in range(8) for s in plan['offsets']}
        check(len(pairs) == 16 and {(r['origin'], r['offset']) for r in pairs} == expected,
              'Wrong origins or shifts')
        controls = {}
        for row in pairs:
            validate_pair(row, plan)
            status = (row['control_failure'], row['rejection'])
            check(controls.setdefault(row['origin'], status) == status,
                  'Two outcomes for one control')


def active(row):
    return bool(row['physics']) and fmean(abs(x) for x in row['pedal_delta']) >= .10


def samples(row, method):
    if method == 'zero':
        return [[(0., 0.)] * len(row['physics'])]
    return row[method]


def error(row, method, component=0, step=None):
    indices = range(len(row['physics'])) if step is None else [step-1]
    return fmean(abs(draw[i][component] - row['physics'][i][component])
                 for draw in samples(row, method) for i in indices)


def mean_speed(row, method, step):
    return fmean(draw[step-1][0] for draw in samples(row, method))


def scores(groups, component=0, step=None, methods=METHODS):
    # First average absolute errors within a pulse, then within a drive.
    by_drive = {}
    for drive, rows in groups.items():
        valid = [r for r in rows if len(r['physics']) >= (step or 1)]
        if valid:
            by_drive[drive] = {k: fmean(error(r, k, component, step) for r in valid)
                               for k in methods}
    aggregate = {k: round(fmean(d[k] for d in by_drive.values()), 8)
                 for k in methods} if by_drive else {}
    return by_drive, aggregate


def direction(groups, step):
    eligible = [r for rows in groups.values() for r in rows
                if len(r['physics']) >= step and abs(r['physics'][step-1][0]) >= 1]
    hits = {}
    for method in (*METHODS, 'pedal'):
        predictions = (r['offset'] if method == 'pedal' else mean_speed(r, method, step)
                       for r in eligible)
        hits[method] = sum(pred*r['physics'][step-1][0] > 0
                           for pred, r in zip(predictions, eligible))
    return dict(eligible=len(eligible), hits=hits)


def example(drive, row):
    steps = {}
    for step in HORIZONS:
        if len(row['physics']) >= step:
            steps[str(step)] = dict(physics=row['physics'][step-1][0], **{
                k: round(mean_speed(row, k, step), 8) for k in METHODS})
    return dict(drive=drive, origin=row['origin'], offset=row['offset'], active=active(row),
                rejection=row['rejection'],
                realized=round(fmean(abs(x) for x in row['pedal_delta']), 8),
                clipped=row['clipped'], steps=steps)


def coverage(rows):
    return dict(attempts=len(rows), active=sum(active(r) for r in rows),
                rejected=sum(r['rejection'] is not None for r in rows),
                failed=sum(bool(r['failure'] or r['control_failure']) for r in rows),
                scored=sum(bool(r['physics']) for r in rows),
                valid_steps=sum(len(r['physics']) for r in rows),
                clipped_pulses=sum(r['clipped'] > 0 for r in rows),
                clipped_commands=sum(r['clipped'] for r in rows))


def summarize(groups):
    speed_by_drive, primary = scores(groups)
    changes = {k: v['augmented'] - v['motion'] for k, v in speed_by_drive.items()}
    leave_out = [fmean(v for k, v in changes.items() if k != drop) for drop in changes]

    def bounds(vals):
        return [round(min(vals), 8), round(max(vals), 8)]

    horizons = {}
    for step in HORIZONS:
        horizons[str(step)] = dict(
            usable=sum(len(r['physics']) >= step for rows in groups.values() for r in rows),
            speed=scores(groups, step=step)[1], yaw=scores(groups, 1, step)[1],
            direction=direction(groups, step))
    return dict(primary=primary, yaw=scores(groups, 1)[1], steps=horizons,
                augmented_minus_motion=round(fmean(changes.values()), 8),
                drive_range=bounds(changes.values()), leave_one_out_range=bounds(leave_out),
                drive_differences={d: round(v, 8) for d, v in changes.items()})


def report(path):
    with gzip.open(path, 'rt') as file:
        payload = json.load(file)
    validate(payload)
    groups = {drive: d['pairs'] for drive, d in payload['drives'].items()}
    selected = {name: [r for r in rows if active(r)] for name, rows in groups.items()}
    rows = [r for group in groups.values() for r in group]
    head = read('evidence/limit/motion.json')
    revised = read('evidence/forecast8/response.json')
    scripts = ('action9/branch.ts', 'action9/run.py', 'pace/physics.ts',
               'limit/motion.py', 'forecast8/run.py', 'forecast8/response.py',
               'distill/fit_probe.py', 'distill/fit_world.py')
    return dict(protocol_sha256=PROTOCOL_SHA, pairs_sha256=digest(path),
                world_sha256=head['world_sha256'], head_sha256=head['head_sha256'],
                revised_sha256=revised['readout_sha256'],
                script_sha256={f: digest('scripts/'+f) for f in scripts},
                summary={**coverage(rows), **summarize(selected)},
                including_small=summarize(groups),
                valid_coverage=coverage([r for r in rows if r['physics']]),
                active_coverage=coverage([r for r in rows if active(r)]),
                drives={d: coverage(group) for d, group in groups.items()},
                examples=[example(name, row) for name, group in groups.items() for row in group])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score', type=Path, help='Print a fresh report for this archive')
    args = parser.parse_args()
    if args.score:
        print(json.dumps(report(args.score), allow_nan=False, indent=2))
    else:
        result = report(OUT / 'pairs.json.gz')
        check(result == read(OUT / 'results.json'), 'Report differs from measured pairs')
        summary = result['summary']
        print(f"Verified {summary['attempts']} pedal changes, {summary['active']} active. "
              f"Speed effect error (km/h) {summary['primary']}")


if __name__ == '__main__':
    main()

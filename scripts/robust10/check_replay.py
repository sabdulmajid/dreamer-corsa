"""Recompute replay metrics from per-window counts. No ML dependencies required."""
import argparse
import json
from itertools import product
from math import fsum, isfinite
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.robust10.verify import (ARMS, FREEZE, HERE, PLAN, ROOT, SEEDS, check,
                                    digest, read, verify_freeze)


COLUMNS = ['frames', 'teacher_brakes', 'missed_brakes', 'false_brakes',
           'high_throttle_when_braking', 'detected', 'steer_error_sum', 'pedal_error_sum']
REPORT = HERE / 'replay.json'


def totals(groups):
    """The first six fields are counts. Errors are sums, never means of window means."""
    rows = list(groups)
    summed = [sum(col) if i < 6 else fsum(col) for i, col in enumerate(zip(*rows, strict=True))]
    result = dict(zip(COLUMNS, summed, strict=True))
    n, brakes, misses, extra, _, _, steering, pedal = summed
    check(0 < brakes < n, 'Both command signs needed for the rate calculation')
    result.update(missed_pct=round(100*misses/brakes, 4), false_pct=round(100*extra/(n-brakes), 4),
                  steering_mae=round(steering/n, 6), pedal_mae=round(pedal/n, 6))
    return result


def validate_group(values, length):
    check(len(values) == len(COLUMNS), 'Wrong columns')
    n, brakes, missed, extra, high, flagged, steering, pedal = values
    check(all(type(i) is int for i in values[:6]) and n == length and
          0 <= high <= missed <= brakes <= n and 0 <= extra <= n-brakes and 0 <= flagged <= n,
          'Impossible counts')
    check(all(isfinite(e) and 0 <= e <= 2*n for e in (steering, pedal)), 'Error out of range')


def key(r):
    return r['arm'], r['fit_seed'], r['condition']


def aggregate(rows):
    original = read(ROOT / 'evidence/memory9/replay.json')
    expected = set(product(ARMS, SEEDS, ('clean', 'black')))
    by_id = {}
    for row in rows:
        k = key(row)
        check(k in expected, 'Duplicate or unexpected recording')
        expected.remove(k)
        check(row['frames'] == 2510 and row['inputs_sha256'] == original['probe_sha256']
              and row['inputs_sha256'] not in original['motion']
              and row['freeze_sha256'] == digest(FREEZE)
              and row['source_sha256'] == digest(ROOT / 'scripts/robust10/replay.py')
              and re.fullmatch('[a-f0-9]{64}', row['signals_sha256']), 'Replay identity')
        check(len(row['windows']) == 39, 'Wrong number of complete blocks')
        for window in row['windows']:
            validate_group(window, 8)
        validate_group(row['other'], 2198)
        check(sum(w[1] for w in row['windows']) == 42 and row['other'][1] == 310, 'Probe changed')
        by_id[k] = row
    check(not expected, 'Missing replay')
    for s in SEEDS:
        ref = by_id['original', s, 'clean']
        for a in ARMS:
            for condition in ('clean', 'black'):
                x, y = by_id[a, s, condition], by_id['original', s, condition]
                check(all(u[:2] == v[:2] and u[5] == v[5] for u, v in
                          zip(x['windows'], y['windows'], strict=True)), 'Unmatched exposure')
                check(x['other'][5] == y['other'][5], 'Unmatched clean alerts')
                if condition == 'clean' and not sum(t[5] for t in [*ref['windows'], ref['other']]):
                    check(x['windows'] == ref['windows'] and x['other'] == ref['other'],
                          'Clean replay diverged without a detection')
    output = {}
    for a in ARMS:
        clean = [by_id[a, s, 'clean'] for s in SEEDS]
        black = [by_id[a, s, 'black'] for s in SEEDS]
        output[a] = dict(
            by_fit={str(s): totals(by_id[a, s, 'black']['windows']) for s in SEEDS},
            blackout=totals(w for r in black for w in r['windows']),
            matched_clean=totals(w for r in clean for w in r['windows']),
            all_clean=totals(w for r in clean for w in [*r['windows'], r['other']]))
    return output


def local_check(row, path):
    """Cross-check every count against the saved signals using independent indexing."""
    import numpy as np
    check(digest(path) == row['signals_sha256'], 'Wrong signals')
    with np.load(path, allow_pickle=False) as z:
        target, obs, detected = z['target'], z['commands'], z['detected']
        check(obs.shape == target.shape == (2510, 2) and np.max(np.abs(obs)) <= 1, 'Commands')
        mask = np.arange(2510) % 64 >= 56
        check(np.array_equal(mask, z['mask']), 'Frame alignment')
        if row['arm'] == 'fallback':
            check(np.all(obs[detected, 1] <= 0), 'Fallback commanded throttle')
        subsets = [*np.flatnonzero(mask).reshape(39, 8), np.flatnonzero(~mask)]
        for idx, g in zip(subsets, [*row['windows'], row['other']], strict=True):
            req = target[idx, 1] < 0
            brake = obs[idx, 1] < 0
            err = abs(obs[idx].astype(float)-target[idx]).sum(axis=0)
            check(g[:6] == [len(idx), sum(req), sum(req & ~brake), sum(~req & brake),
                            sum(req & (obs[idx, 1] >= .99)), sum(detected[idx])]
                  and np.allclose(err, g[6:], atol=1e-9, rtol=0), 'Inconsistent window')
        return target.copy()


def verify(folder=None):
    verify_freeze(read(PLAN), read(FREEZE))
    if folder:
        rows, target = [], None
        for p in folder.glob('*/result.json'):
            row = read(p)
            labels = local_check(row, p.with_name('signals.npz'))
            check(target is None or (labels == target).all(), 'Different recorded labels')
            target = labels
            rows.append(row)
    else:
        rows = read(REPORT)['rows']
    rows.sort(key=key)
    report = dict(columns=COLUMNS, scores=aggregate(rows), rows=rows)
    if folder:
        with REPORT.open('x') as file:
            json.dump(report, file, allow_nan=False, separators=(',', ':'))
            file.write('\n')
    check(report == read(REPORT), 'Replay scores changed')
    return report['scores']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', type=Path, help='Recompute from local signals and write once')
    args = parser.parse_args()
    for arm, values in verify(args.publish).items():
        r = values['blackout']
        print(f"{arm}: missed {r['missed_brakes']}/{r['teacher_brakes']}, "
              f"false brakes {r['false_brakes']}/{r['frames']-r['teacher_brakes']}")

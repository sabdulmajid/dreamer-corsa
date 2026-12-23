"""Summarize each reached interruption without publishing trajectories or images."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean

from scripts.robust10.verify import HERE, REPORT, check, digest, read

TABLE = HERE / 'events.csv'
KEYS = ['fit_seed', 'case', 'arm']
EVENT = ['kind', 'start', 'steps', 'detected']
METRICS = ['entry_kmh', 'exit_kmh', 'mean_throttle_pct', 'mean_brake_pct']
COLUMNS = KEYS + EVENT + METRICS + ['first_view_state_sha256']


def key(r):
    return tuple(str(r[k]) for k in KEYS)


def summarize(trial, records):
    """Action at i moves state i to i+1. Even a truncated window has an exit state."""
    check(len(records) == trial['actions'] + 1, 'Wrong action count')
    for n, event in enumerate(trial['events']):
        start = event['start']
        stop = start + event['steps']
        segment = records[start:stop]
        check(all(r['fault'] == event['kind'] for r in segment)
              and sum(r['bad'] for r in segment) == event['detected'], 'Different exposure')
        pedals = [r['action'][1] for r in segment]
        metrics = [records[i]['state']['speed_mps'] * 3.6 for i in (start, stop)]
        metrics += [100 * mean(max(0., sign * p) for p in pedals) for sign in (1, -1)]
        prefix = ''
        if n == 0:
            # Include the state when the fault starts. Exclude the response to that fault.
            h = sha256()
            for i, r in enumerate(records[:start+1]):
                item = [r['state'], r['action'] if i < start else None]
                h.update(json.dumps(item, sort_keys=True, allow_nan=False).encode())
            prefix = h.hexdigest()
        yield [*key(trial), *(str(event[k]) for k in EVENT), *(f'{x:.4f}' for x in metrics), prefix]


def export(trials, folder):
    rows = []
    for trial in trials:
        if trial['events']:
            trace = folder / '-'.join(key(trial)) / 'trace.jsonl.gz'
            check(digest(trace) == trial['trace_sha256'], 'Trace differs from public record')
            with gzip.open(trace, 'rt') as f:
                rows.extend(summarize(trial, list(map(json.loads, f))))
    return rows


def validate(trials, rows):
    expected = [(trial, n, e) for trial in trials for n, e in enumerate(trial['events'])]
    check(len(expected) == len(rows), 'Missing or extra event')
    seen = defaultdict(list)
    for (trial, n, event), row in zip(expected, rows, strict=True):
        check(len(row) == len(COLUMNS) and row[:7] ==
              [*key(trial), *(str(event[k]) for k in EVENT)], 'Event identity')
        v, w, throttle, brake = map(float, row[7:11])
        check(all(isfinite(x) for x in (v, w, throttle, brake))
              and max(v, w) <= trial['peak_from_reset_kmh'] + .01
              and min(throttle, brake) >= 0 and throttle + brake <= 100.0001, 'Telemetry bounds')
        if trial['arm'] == 'fallback' and event['detected'] == event['steps']:
            check(throttle == 0, 'Positive throttle during a detected outage')
        if n == 0:
            check(re.fullmatch('[0-9a-f]{64}', row[-1]), 'Missing first-state digest')
            seen[key(trial)[:2]].append((row[-1], v))
        else:
            check(not row[-1], 'Only hash the common approach')
    return sum(len(group) == 4 and len(set(group)) == 1 for group in seen.values())


def identical_approaches(trials, rows):
    """Post hoc sensitivity check. Keep the main result over every scheduled pair."""
    from scripts.robust10.verify import compare

    history = {tuple(r[:3]): r[-1] for r in rows if r[-1]}
    by_key = {key(r): r for r in trials}
    pairs = []
    for seed, case, arm in history:
        if arm == 'memory':
            m, f = (seed, case, arm), (seed, case, 'fallback')
            if history[m] == history.get(f):
                pairs.append((by_key[m], by_key[f]))
    return compare(pairs)


def verify(folder=None):
    trials = read(REPORT)['attempts']
    if folder:
        rows = export(trials, folder)
        validate(trials, rows)
        if not TABLE.exists():
            with TABLE.open('x', newline='') as f:
                csv.writer(f, lineterminator='\n').writerows([COLUMNS, *rows])
    with TABLE.open(newline='') as f:
        header, *published = csv.reader(f)
    check(header == COLUMNS and (not folder or rows == published), 'Event table changed')
    matched = validate(trials, published)
    print(f'{len(published)} interruptions. Identical state and command histories up to '
          f'the first fault in {matched}/30 four-driver groups.')
    s = identical_approaches(trials, published)
    print(f"Post hoc check on {s['pairs']} identical approaches. Valid finishes for memory "
          f"{s['both_valid'] + s['candidate_only']}, fallback {s['both_valid'] + s['reference_only']}.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', type=Path, help='Generate once, or compare with private traces')
    verify(parser.parse_args().traces)

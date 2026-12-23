"""Score one deterministic speed-difference curve per valid LC26 pedal change."""
import argparse
import gzip
import json
import math
from pathlib import Path

if __package__:
    from .verify import OUT, active, check, digest, read, scores, validate
else:
    from verify import OUT, active, check, digest, read, scores, validate


def references():
    path = OUT / 'pairs.json.gz'
    check(digest(path) == read(OUT / 'results.json')['pairs_sha256'], 'Changed public archive')
    with gzip.open(path, 'rt') as file:
        data = json.load(file)
    validate(data)
    return {(drive, r['origin'], r['offset']): r
            for drive, d in data['drives'].items() for r in d['pairs'] if r['physics']}


def template(pairs):
    return [dict(drive=d, origin=i, offset=s, pedal_delta=r['pedal_delta'],
                 speed_kmh=[0.] * len(r['physics'])) for (d, i, s), r in pairs.items()]


def unique_fields(items):
    obj = dict(items)
    check(len(obj) == len(items), 'Repeated JSON field')
    return obj


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def score(entries, pairs):
    check(isinstance(entries, list), 'Expected a JSON array')
    seen, groups = set(), {}
    for entry in entries:
        check(isinstance(entry, dict) and set(entry) == {
            'drive', 'origin', 'offset', 'pedal_delta', 'speed_kmh'}, 'Wrong forecast fields')
        key = entry['drive'], entry['origin'], entry['offset']
        check(isinstance(key[0], str) and type(key[1]) is int and finite(key[2])
              and key in pairs, f'Unexpected pair {key}')
        check(key not in seen, f'Repeated pair {key}')
        seen.add(key)
        target = pairs[key]
        pedal, curve = entry['pedal_delta'], entry['speed_kmh']
        check(pedal == target['pedal_delta'] and all(map(finite, pedal)),
              f'Changed pedal inputs for {key}')
        check(isinstance(curve, list) and len(curve) == len(target['physics'])
              and all(map(finite, curve)), f'Expected one finite speed curve for {key}')
        # Reuse the official metric. The scorer reads only column zero (speed).
        groups.setdefault(key[0], []).append(dict(target, candidate=[[[x] for x in curve]]))
    check(seen == pairs.keys(), f'Missing {len(pairs)-len(seen)} forecasts')
    selected = {d: [r for r in rows if active(r)] for d, rows in groups.items()}
    return dict(scored=len(seen), active=sum(map(len, selected.values())),
                primary_speed_mae_kmh=scores(selected, methods=('candidate',))[1]['candidate'],
                all_valid_speed_mae_kmh=scores(groups, methods=('candidate',))[1]['candidate'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--template', action='store_true', help='Print a zero-change baseline')
    mode.add_argument('forecasts', type=Path, nargs='?', help='JSON file based on the template')
    args = parser.parse_args()
    try:
        pairs = references()
        if args.template:
            print(json.dumps(template(pairs), allow_nan=False, indent=2))
        else:
            entries = json.loads(args.forecasts.read_bytes(), object_pairs_hook=unique_fields)
            print(json.dumps(score(entries, pairs), allow_nan=False, indent=2))
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()

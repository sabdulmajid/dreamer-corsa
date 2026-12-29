"""Paired frozen-driver comparisons. Never substitute a partial lap for a finish."""
import argparse
import gzip
import json
from pathlib import Path
import statistics

import numpy as np
from scripts.evidence.audit_game import sha256, require
from .check import movement


def matched(rows, names):
    """Pair by rendering device and inference seed. Accept only a full design."""
    table = {}
    for row in rows:
        key = (row['renderer'], row['policy_seed'])
        arms = table.setdefault(key, {})
        name = row.get('target', row['arm'])
        require(not row['smoke'] and name in names and name not in arms, 'Unexpected trial')
        require(row.get('reproduced_actions') == row['actions'] > 0, 'Missing action replay')
        require(row['native_valid_lap'] == (row['native_lap_ms'] is not None)
                == ('timed' in row), 'Invalid clock')
        arms[name] = row
    require(bool(table) and all(set(v) == set(names) for v in table.values()),
            'Missing comparison')
    for field in ('environment_seed', 'game_commit', 'track_sha256', 'weights_sha256', 'driver'):
        require(len({r[field] for r in rows}) == 1, f'Mixed {field}')
    return list(table.values())


def common_section(folder, trial, distance):
    """Estimate metrics on an equal distance before any failure. Diagnostic only."""
    path = folder/'trace.jsonl.gz'
    require(sha256(path) == trial['trace_sha256'], 'Trace mismatch')
    require(0 < distance < trial['on_road_timed_m'], 'Not a common distance')
    ticks = []
    previous = None
    with gzip.open(path, 'rt') as f:
        for line in f:
            info = json.loads(line)['info']
            if info['native_out_lap']:
                continue
            now, s = info['native_current_lap_ms'], info['track_s_m']
            start = info['native_physics_time_ms'] - now
            controls = info['applied_controls_per_tick']
            require(info['first_failure_tick'] is None and not info['off_track_time_s']
                    and not info['wall_contact_time_s'], 'Section includes a fault')
            ticks.extend(t for t in controls if t['tick']*2 > start)
            if previous:
                then, before = previous
                require(now-then == 40 and 0 < s-before < 15, 'Discontinuous record')
                if before < distance <= s:
                    elapsed = then + (now-then)*(distance-before)/(s-before)
                    u = [[t['steer'], t['throttle']-t['brake']]
                         for t in ticks if t['tick']*2-start <= elapsed]
                    require(len(u) == int(elapsed/2) and len(u) > 50, 'Incomplete controls')
                    return dict(ms=round(elapsed), **movement(np.array(u)))
            previous = now, s
    raise ValueError('No crossing')


def compare(a, b):
    """Positive time saved or percent reduction favours b."""
    ref, new = a['mean_abs_100ms'], b['mean_abs_100ms']
    return dict(saved_ms=a['ms'] - b['ms'], steer_reduction_pct=100*(1-new[0]/ref[0]),
                pedal_reduction_pct=100*(1-new[1]/ref[1]))


def pairs(groups, names):
    result = {}
    for name in names:
        values = [group[name] for group in groups]
        valid = [r for r in values if r['native_valid_lap']]
        shared = []
        section = []
        for group in groups:
            a, b = group[names[0]], group[name]
            if a['native_valid_lap'] and b['native_valid_lap']:
                shared.append(compare(*[dict(ms=r['native_lap_ms'], **r['timed']) for r in (a,b)]))
            if 'section' in a:
                section.append(compare(a['section'], b['section']))

        def med(samples):
            return {k: round(statistics.median(r[k] for r in samples), 4)
                    for k in samples[0]} if samples else None

        result[name] = dict(attempts=len(values), finishes=len(valid),
                            best_ms=min((r['native_lap_ms'] for r in valid), default=None),
                            paired_finishes=len(shared), paired_lap_median=med(shared),
                            paired_section_median=med(section))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arms', nargs='+', required=True)
    p.add_argument('--section-m', type=int)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data', nargs=2, action='append', required=True, metavar=('AUDIT','FOLDER'))
    args = p.parse_args()
    trials = []
    for audit, parent in args.data:
        rows = json.loads(Path(audit).read_bytes())
        for trial in rows if isinstance(rows,list) else [rows]:
            if args.section_m:
                path = Path(parent) / f"{trial['policy_seed']}-{trial['arm']}"
                trial['section'] = common_section(path, trial, args.section_m)
            trials.append(trial)
    groups = matched(trials, args.arms)
    summary = pairs(groups, args.arms)
    with args.output.open('x') as f:
        json.dump(dict(baseline=args.arms[0], section_m=args.section_m, summary=summary, rows=trials),
                  f, allow_nan=False, indent=2)
    print(json.dumps(summary, indent=2))

"""Audit the published replay aggregates with the standard library."""
import argparse
import csv
import hashlib
import json
from math import fsum
from pathlib import Path
import re
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'evidence/memory9'
PLAN = EVIDENCE / 'plan.json'
INPUT = ROOT / 'evidence/pace/high-speed-data.json'
COLUMNS = ('fit_seed', 'arm', 'block', 'frames', 'window_frames', 'steer', 'pedal',
           'window_steer', 'window_pedal', 'black_steer', 'black_pedal',
           'teacher_brakes', 'actor_brakes', 'window_brakes', 'window_coasts', 'clean_hits',
           'black_hits', 'black_high_brake', 'black_high_other', 'min_black_pedal')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def brake_counts(records):
    """Audit the post-hoc sign and near-full-throttle counts separately from the MAEs."""
    teacher, fits = {}, {}
    for (seed, arm, block), row in records.items():
        size, count = int(row['frames']), int(row['window_frames'])
        ref, actor, braking, coast, clean, dark, high, other = [int(row[k]) for k in COLUMNS[11:19]]
        check(0 <= braking <= ref <= size and 0 <= coast <= count - braking and
              0 <= actor <= size and 0 <= clean <= min(braking, actor) and
              0 <= dark <= braking and 0 <= high <= braking - dark and
              0 <= other <= count - braking, 'Invalid pedal count')
        labels = (ref, braking, coast, count - braking - coast)
        check(teacher.setdefault(block, labels) == labels, 'Mismatched teacher commands')
        fit = fits.setdefault(f'{arm}-{seed}', dict(actor_brakes=0, clean_hits=0, black_hits=0,
                              black_high_brake=0, black_high_other=0, min_black_pedal=None))
        for field in ('actor_brakes', 'clean_hits', 'black_hits', 'black_high_brake', 'black_high_other'):
            fit[field] += int(row[field])
        if braking:
            low = float(row['min_black_pedal'])
            check(-1 <= low <= 1 and (low < 0) == (dark > 0) and
                  (low >= .99) == (high == braking), 'Inconsistent blackout pedal minimum')
            fit['min_black_pedal'] = min(low, fit['min_black_pedal'] if fit['min_black_pedal'] is not None else 1.)
        else:
            check(row['min_black_pedal'] == '', 'Unexpected pedal minimum')
    total, brake, coast, throttle = [sum(x) for x in zip(*teacher.values())]
    return dict(teacher_brakes=total, window_brakes=brake, window_coasts=coast,
                window_throttle=throttle, windows_with_brakes=sum(t[1] > 0 for t in teacher.values()),
                per_fit=fits)


def aggregate(rows, plan, frames):
    """Require one row per arm, seed and block. Weight the last partial block by length."""
    width = plan['replay']['block_length']
    count = plan['replay']['black_frames']
    seeds = plan['training']['fit_seeds']
    arms = plan['arms']
    blocks = range((frames + width - 1) // width)
    expected = {(s, a, b) for s in seeds for a in arms for b in blocks}
    sums, records = {}, {}
    for row in rows:
        key = int(row['fit_seed']), row['arm'], int(row['block'])
        check(key in expected, 'Duplicate or unknown block')
        expected.remove(key)
        records[key] = row
        size = min(width, frames - width * key[2])
        window = count if size == width else 0
        check(int(row['frames']) == size and int(row['window_frames']) == window, 'Block length')
        values = tuple(float(row[k]) for k in COLUMNS[5:11])
        for i, value in enumerate(values):
            check(0 <= value <= 2 * (size if i < 2 else window), 'Impossible error sum')
        check(all(values[2 + i] <= values[i] for i in (0, 1)), 'Window exceeds full error')
        sums[key] = values
    check(not expected, 'Missing block')
    windows = frames // width * count
    scores = {}
    for seed in seeds:
        for arm in arms:
            scores[f'{arm}-{seed}'] = [
                fsum(sums[seed, arm, b][i] for b in blocks) / (frames if i < 2 else windows)
                for i in range(6)]
    means = {arm: [fsum(scores[f'{arm}-{s}'][i] for s in seeds) / len(seeds)
                   for i in range(6)] for arm in arms}
    paired = [fsum(scores[f'full-{s}'][i] - scores[f'reset-{s}'][i]
                   for s in seeds) / len(seeds) for i in range(6)]
    return dict(frames=frames, window_frames=windows, mae_columns=list(COLUMNS[5:11]),
                per_fit=scores, mean=means, full_minus_reset=paired, posthoc_brakes=brake_counts(records))


def compare_reference(reference, weights, report):
    """NPZ files contain one NPY member per array. Compare bytes without a model runtime."""
    check(weights is not None, '--reference also requires --weights')
    check(digest(reference) == report['reference_sha256'], 'Wrong published LC26 weights')
    with ZipFile(reference) as original:
        arrays = set(original.namelist()) - {'baseline/w2.npy'}
        check(len(arrays) == report['reference_arrays'], 'Reference array count')
        for key in report['weights_sha256']:
            with ZipFile(weights / f'{key}.npz') as fit:
                check(sorted(fit.namelist()) == sorted(arrays | {'arm.npy', 'seed.npy'}),
                      f'Array names in {key}')
                for name in arrays:
                    if key != 'full-367' and (name.startswith('pol/') or name == 'projection.npy'):
                        continue
                    source = 'baseline/w2.npy' if name == 'camera/w2.npy' else name
                    check(fit.read(name) == original.read(source), f'Array mismatch in {key} {name}')


def verify(folder=EVIDENCE, weights=None, reference=None):
    plan, motion, report = read(PLAN), read(INPUT)['episodes'], read(folder / 'replay.json')
    spec = plan['training']
    check(set(plan['arms']) == {'full', 'reset', 'road'} and
          spec['fit_seeds'] == [367, 368, 369], 'Arm or fitting seed changed')
    check(report['reference_sha256'] == read(ROOT / 'evidence/guidance8/plan.json')['weights_sha256']
          and report['reference_arrays'] == 98, 'Reference policy changed')
    check(re.fullmatch('[0-9a-f]{64}', report['predictions_sha256']), 'Predictions digest')
    source = read(ROOT / 'evidence/limit/d-training.json')
    camera = read(ROOT / 'evidence/distill/camera.json')
    d = source['learners']['d']
    check(report['plan_sha256'] == digest(PLAN), 'Protocol hash')
    check(spec['world_sha256'] == source['adapted_world_sha256'] and
          spec['camera_sha256'] == d['camera_sha256'], 'Frozen inputs')
    check((spec['ceiling_mps'], spec['bend_accel'], spec['throttle_gain']) ==
          tuple(d['settings'][k] for k in ('ceiling', 'bend_accel', 'throttle_gain')), 'Fit targets')
    check(report['input_rows'] == d['reference_and_teacher_examples'] and
          report['direct_rows'] == d['direct_teacher_examples'] and
          report['updates'] == d['actor_updates'] == spec['updates'], 'Fit budget')
    check(report['datasets'] == camera['dataset_manifest_sha256'] and
          report['motion'] == [x['sha256'] for x in motion[1:]] and
          report['probe_sha256'] == motion[0]['sha256'] and
          report['probe_sha256'] not in report['motion'], 'Recording split')
    check(digest(folder / 'blocks.csv') == report['blocks_sha256'], 'Block digest')
    with (folder / 'blocks.csv').open(newline='') as stream:
        rows = csv.DictReader(stream)
        check(rows.fieldnames == list(COLUMNS), 'Block columns')
        scores = aggregate(rows, plan, motion[0]['transitions'])
    check(scores == report['scores'], 'Replay aggregate')
    hashes = report['weights_sha256']
    check(set(hashes) == set(scores['per_fit']) and len(set(hashes.values())) == len(hashes),
          'Missing or repeated archives')
    for key, sha in hashes.items():
        check(re.fullmatch('[0-9a-f]{64}', sha), 'Invalid weight hash')
        if weights is not None:
            check(digest(weights / f'{key}.npz') == sha, f'Changed weights for {key}')
    if reference is not None:
        compare_reference(reference, weights, report)
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, help='Optionally verify all nine local archives')
    parser.add_argument('--reference', type=Path, help='Also compare frozen arrays and full-367')
    args = parser.parse_args()
    result = verify(weights=args.weights, reference=args.reference)
    if args.reference:
        print('Verified all frozen arrays and all 98 reference arrays for full-367.')
    print(f"Verified {len(result['per_fit'])} fits, {result['frames']} commands, "
          f"{result['window_frames']} blackout rows per fit.")
    print('MAE columns:', ', '.join(result['mae_columns']))
    for name, values in result['mean'].items():
        print(name, ' '.join(f'{x:.6f}' for x in values))
    print('full minus reset', ' '.join(f'{x:.6f}' for x in result['full_minus_reset']))
    brakes = result['posthoc_brakes']
    print('Post-hoc braking check across the nine fits')
    for name, item in brakes['per_fit'].items():
        print(f"{name}: {item['clean_hits']} clean, {item['black_hits']} black "
              f"out of {brakes['window_brakes']} teacher brake requests.")

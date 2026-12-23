"""Measure what the original 1.00 road camera sees in a fully black RGB image."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'evidence/closed9/probe.json'
REPLAY = ROOT / 'evidence/memory9/replay.json'
WEIGHTS = ROOT / 'runs/weights/lc26-rise-v1.npz'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def measure(weights, motion=None):
    import jax.numpy as jnp
    import numpy as np
    from corsa_learning.visual_actor import camera
    replay = json.loads(REPLAY.read_bytes())
    check(digest(weights) == replay['reference_sha256'], 'Unexpected LC26 weights')
    with np.load(weights, allow_pickle=False) as archive:
        params = {k.split('/')[1]: archive[k] for k in archive.files if k.startswith('camera/')}
        params['w2'] = archive['baseline/w2']

    def estimate(rgb):
        result = np.asarray(camera(params, jnp.asarray(rgb)), np.float64)
        return result[:, 0], 3.6 * (20 + result[:, 1])

    blank = np.zeros((1, 64, 64, 3), np.uint8)
    bend, target = estimate(blank)
    report = dict(weights_sha256=digest(weights), camera_setting=1.0,
                  black_bend=float(bend[0]), black_target_kmh=round(float(target[0]), 3))
    if motion is None:
        return report
    check(digest(motion) == replay['probe_sha256'], 'Expected Motion 01')
    spec = json.loads((REPLAY.parent / 'plan.json').read_bytes())['replay']
    width = spec['block_length']
    with np.load(motion, allow_pickle=False) as file:
        pedal = file['action'][:, 1]
        windows = np.arange(width, len(pedal)+1, width)[:, None]
        rows = (windows + np.arange(-spec['black_frames'], 0)).ravel()
        rows = rows[pedal[rows] < 0]
        speed = file['proprio'][rows, 0].astype(np.float64) * 3.6
        _, normal = estimate(file['image'][rows])

    def span(x):
        return [round(float(x.min()), 3), round(float(x.max()), 3)]

    report['braking_subset'] = dict(motion_sha256=digest(motion), count=len(rows),
        speed_range_kmh=span(speed), normal_target_range_kmh=span(normal),
        normal_below_speed=int((normal < speed).sum()), black_above_speed=int((target[0] > speed).sum()))
    return report


def verify(data, observed=None):
    replay = json.loads(REPLAY.read_bytes())
    subset = data['braking_subset']
    check(data['weights_sha256'] == replay['reference_sha256'] and data['camera_setting'] == 1.0
          and subset['motion_sha256'] == replay['probe_sha256'], 'Wrong camera or drive')
    expected = replay['scores']['posthoc_brakes']['window_brakes']
    check(subset['count'] == subset['normal_below_speed'] == subset['black_above_speed'] == expected,
          'Incorrect braking subset')
    check(data['black_bend'] == 0 and subset['speed_range_kmh'][1] < data['black_target_kmh'],
          'Unexpected black-frame response')
    if observed is not None:
        for k, value in observed.items():
            if k == 'black_target_kmh':
                check(math.isclose(value, data[k], abs_tol=.02), 'Changed camera prediction')
            else:
                check(value == data[k], f'Mismatched {k}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check the public summary only')
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--motion', type=Path, help='Optional archived Motion 01 recording')
    parser.add_argument('--write', action='store_true', help='Create a new record from Motion 01')
    args = parser.parse_args()
    if args.write and (args.check or not args.motion):
        parser.error('--write requires --motion and a camera run')
    observed = None if args.check else measure(args.weights, args.motion)
    if args.write:
        verify(observed)
        with REPORT.open('x') as stream:
            json.dump(observed, stream, indent=2, allow_nan=False)
            stream.write('\n')
    record = json.loads(REPORT.read_bytes())
    verify(record, observed)
    if observed is None:
        print('Checked the published black-frame camera summary.')
    else:
        print(f"Black RGB · predicted bend {observed['black_bend']:.1f} · "
              f"camera target {observed['black_target_kmh']:.1f} km/h")
        print('Camera estimate only. No steering or pedal was sent.')

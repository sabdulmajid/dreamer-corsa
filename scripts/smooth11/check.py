"""Validate the original game clock and measure applied controls on the timed lap."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
from scripts.distill.audit_transfer import measure
from scripts.evidence.audit_game import audit_records, require, sha256
from scripts.limit.splits import timed
from scripts.pace.gap import crossings
from .control import command


def movement(controls):
    """One normalized unit is full pedal travel or center to full steering lock."""
    changes = abs(controls[50:] - controls[:-50])
    return dict(mean_abs_100ms=changes.mean(axis=0).tolist(),
                p95_abs_100ms=np.percentile(changes, 95, axis=0).tolist(),
                full_throttle_pct=100 * np.mean(controls[:, 1] >= .95),
                braking_pct=100 * np.mean(controls[:, 1] <= -.05))


def metrics(records):
    final = records[-1]['info']
    points, ticks = timed(records, final['native_last_lap_ms'])
    u = np.asarray([[c['steer'], c['throttle'] - c['brake']] for c in ticks])
    speed = [v for t, s, v in points if t <= final['native_last_lap_ms']]
    return dict(**movement(u), start_kmh=speed[0], peak_kmh=max(speed),
                markers=crossings(points, final['native_last_lap_ms'],
                                  [429,890,1323,2347,2719,3381,3427,3794,4071,4152,4285,4515,4629,4983]))


def audit(folder, weights, replay=False):
    from .drive import identity
    row = json.loads((folder/'result.json').read_bytes())
    trace, inputs = folder/'trace.jsonl.gz', folder/'inputs.npz'
    require(row['trace_sha256'] == sha256(trace) and row['inputs_sha256'] == sha256(inputs),
            'Changed trace or cameras')
    require(all(row[k] == v for k, v in identity(weights).items()), 'Source mismatch')
    with gzip.open(trace, 'rt') as f:
        records = list(map(json.loads, f))
    actions = np.asarray([r['action'] for r in records], np.float32)
    proof = {**audit_records(records, actions), **measure(records)}
    proof['sector_ms'] = records[-1]['info']['native_sector_times_ms']
    if not proof['native_valid_lap']:
        proof.update(sector_ms=None, native_lap_ms=None)
    require(all(row[k] == v for k,v in proof.items()), 'Verdict differs from trace')
    require(not actions[-1].any() and np.all(abs(actions) <= 1.), 'Commands out of range')
    motion = np.asarray([[r['state']['speed_mps'], r['state']['yaw_rate']] for r in records], np.float32)
    raw = np.asarray([r['proposal'] for r in records], np.float32)
    last = None
    for j,r in enumerate(records[:-1]):
        require(r['info']['seed'] == row['environment_seed'] == 1
                and r['info']['initial_speed_mps'] == 5
                and r['info']['fidelity']['webgl_renderer'] == row['renderer'], 'Wrong starting condition')
        last = command(row['arm'], raw[j], last, motion[j])
        require(np.array_equal(last, actions[j]), 'Changed action')
    with np.load(inputs, allow_pickle=False) as data:
        imgs = data['image']
    require(imgs.shape == (len(records),64,64,3) and imgs.dtype == np.uint8
            and not np.array_equal(imgs[0], imgs[-1]), 'Invalid camera sequence')
    if proof['native_valid_lap']:
        row['timed'] = metrics(records)
    if replay:
        from .drive import decide, load_driver, policy_args
        from corsa_learning.audit_policy import observation_spaces
        import elements
        shape = SimpleNamespace(obs_space=observation_spaces(),
                                act_space={'action': elements.Space(np.float32, (2,), -1, 1)})
        args = SimpleNamespace(weights=weights, seed=row['policy_seed'])
        with tempfile.TemporaryDirectory() as path:
            policy, carry = load_driver(shape, policy_args(args), Path(path))
            last = None
            for j in range(len(actions)-1):
                obs = dict(image=imgs[j], proprio=motion[j], is_first=np.bool_(j==0),
                           is_last=np.bool_(False), is_terminal=np.bool_(False))
                carry, proposal, last = decide(policy, carry, obs, last, row['arm'])
                require(np.array_equal(raw[j],proposal) and np.array_equal(last,actions[j]),
                        f'Inference differs at {j}. Check the platform and JAX runtime.')
        row['reproduced_actions'] = len(actions)-1
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    parser.add_argument('--weights', type=Path, default=Path('runs/weights/lc26-rise-v1.npz'))
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    if a.replay:
        import portal
        portal.setup(ipv6=False)
    results = []
    for d in a.folders:
        r = audit(d, a.weights, a.replay)
        print(d.name, r['native_lap_ms'], r['termination_reason'], r['timed_pct'],
              r.get('timed',{}).get('mean_abs_100ms'), r.get('reproduced_actions'), flush=True)
        results.append(r)
    with a.output.open('x') as f:
        json.dump(results, f, allow_nan=False, indent=2)

"""Replay one recorded RISE trajectory with clean and intermittently black RGB."""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import portal

from corsa_env.env import CorsaEnv
from corsa_learning.common import agent_for, configuration
from corsa_learning.portable import WEIGHTS_SHA256
from corsa_learning.visual_actor import actor_input
from scripts.distill.fit_world import load_motion
from scripts.memory9.policy import load_arm
from scripts.memory9.train import features_by_arm
from scripts.memory9.verify import PLAN, COLUMNS, aggregate, check, digest, read, verify


def blackout(episode, width, count):
    """Black out only the last decisions of each *complete* block."""
    images = episode.data['image'].copy()
    rows = np.arange(len(images) - 1)  # skip the terminal observation
    mask = (rows % width >= width - count) & (rows < len(rows) // width * width)
    images[np.flatnonzero(mask)] = 0
    return replace(episode, data={**episode.data, 'image': images}), mask


def blocks(seed, arm, target, clean, dark, width, mask):
    for values in (target, clean, dark):
        check(values.shape == (len(mask), 2) and np.all(np.abs(values) <= 1.), 'Action range')
    clean_err = np.abs(clean.astype(np.float64) - target)
    dark_err = np.abs(dark.astype(np.float64) - target)
    for start in range(0, len(target), width):
        sl = slice(start, start + width)
        window = mask[sl]
        sums = [x.sum(axis=0) for x in (clean_err[sl], clean_err[sl][window], dark_err[sl][window])]
        # Post hoc. A lower mean error can hide the wrong pedal during braking.
        teacher = target[sl, 1]
        brake = window & (teacher < 0)
        missing = dark[sl, 1]
        yield (seed, arm, start // width, len(window), int(window.sum()), *np.concatenate(sums),
               (teacher < 0).sum(), (clean[sl, 1] < 0).sum(), brake.sum(),
               (window & (teacher == 0)).sum(), (clean[sl, 1][brake] < 0).sum(),
               (missing[brake] < 0).sum(), (missing[brake] >= .99).sum(),
               (missing[window & ~brake] >= .99).sum(),
               float(missing[brake].min()) if brake.any() else '')


def read_fits(folder, reference, plan):
    """Check the frozen tensors against the published 1.00 policy on every fit."""
    check(digest(reference) == WEIGHTS_SHA256, 'Unexpected reference bundle')
    with np.load(reference, allow_pickle=False) as archive:
        baseline = dict(archive)
    baseline['camera/w2'] = baseline.pop('baseline/w2')
    report = dict(plan_sha256=digest(PLAN), weights_sha256={}, reference_sha256=WEIGHTS_SHA256,
                  reference_arrays=len(baseline), jax=jax.__version__, numpy=np.__version__)
    fits = {}
    for seed in plan['training']['fit_seeds']:
        for arm in plan['arms']:
            key = f'{arm}-{seed}'
            meta = read(folder / f'{key}.json')
            path = folder / f'{key}.npz'
            check((meta['arm'], meta['fit_seed']) == (arm, seed), 'Wrong fit identifier')
            check(digest(path) == meta['weights_sha256'], 'Archive hash')
            report['weights_sha256'][key] = meta['weights_sha256']
            for name in ('plan_sha256', 'datasets', 'motion', 'input_rows', 'direct_rows', 'updates'):
                check(report.setdefault(name, meta[name]) == meta[name], 'Inconsistent training')
            check(meta['updates'] == meta['history'][-1]['step'] == plan['training']['updates'],
                  'Unfinished fit')
            with np.load(path, allow_pickle=False) as archive:
                arrays = dict(archive)
            check(arrays.pop('arm').item() == arm and arrays.pop('seed').item() == seed, 'Archive ID')
            check(arrays.keys() == baseline.keys(), 'Archive schema')
            for k, a in arrays.items():
                check(a.shape == baseline[k].shape and a.dtype == np.float32 and np.isfinite(a).all(),
                      f'Invalid parameter {k}')
                if key == 'full-367' or not (k.startswith('pol/') or k == 'projection'):
                    check(np.array_equal(a, baseline[k]), f'Baseline mismatch for {key} {k}')
            fits[seed, arm] = {k: a for k, a in arrays.items() if k.startswith('pol/') or k == 'projection'}
    return fits, report


def replay(agent, weights, episode, fits, spec):
    # Keep parameters separate from features, as in scripts/distill/fit_actor.py.
    pure = nj.pure(lambda x: agent.model.pol(x, bdims=1)['action'].pred())

    @jax.jit
    def mean(params, projection, features):
        x = actor_input(*features, projection)
        pred = pure(params, x, seed=0, create=False, modify=False)[1]
        return jnp.clip(pred, -1., 1.)

    dark, mask = blackout(episode, spec['block_length'], spec['black_frames'])
    check(dark.data['action'] is episode.data['action'], 'Changed replay commands')
    predictions = {}
    for condition, ep in [('clean', episode), ('black', dark)]:
        for arm, features in features_by_arm(agent, [ep], weights, spec['posterior_seed']):
            for (seed, name), actor in fits.items():
                if name != arm:
                    continue
                params = {k: v for k, v in actor.items() if k.startswith('pol/')}
                pred = mean(*jax.device_put((params, actor['projection'], features)))
                predictions[f'{arm}-{seed}-{condition}'] = np.asarray(jax.device_get(pred))
    return predictions, mask


def write_report(out, report, plan, preds, target, mask):
    path = out / 'blocks.csv'
    with path.open('x', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(COLUMNS)
        for seed in plan['training']['fit_seeds']:
            for arm in plan['arms']:
                key = f'{arm}-{seed}'
                writer.writerows(blocks(seed, arm, target, preds[key + '-clean'], preds[key + '-black'],
                                        plan['replay']['block_length'], mask))
    report['blocks_sha256'] = digest(path)
    report['predictions_sha256'] = digest(out / 'predictions.npz')
    with path.open(newline='') as stream:
        report['scores'] = aggregate(csv.DictReader(stream), plan, len(target))
    (out / 'replay.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('weights', 'reference', 'motion', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    plan = read(PLAN)
    fits, report = read_fits(args.weights, args.reference, plan)
    (episode,), (entry,) = load_motion(args.motion, probe=True)
    report['probe_sha256'] = entry['sha256']
    check(report['probe_sha256'] not in report['motion'], 'Probe in training data')
    args.out.mkdir(parents=True, exist_ok=False)
    portal.setup(ipv6=False)
    # GameEnv inherits the observation and control spaces from CorsaEnv.
    # Only the array shapes are needed here. No simulator steps are taken.
    env = CorsaEnv(backend='mock')
    cfg = configuration(SimpleNamespace(logdir=args.out, model='size1m', seed=0,
                                        platform='cpu', batch_size=8, batch_length=64))
    agent = agent_for(cfg, env)
    env.close()
    policy = load_arm(agent, args.weights / 'full-367.npz')
    spec = plan['replay']
    preds, mask = replay(agent, policy.adapter['camera'], episode, fits, spec)
    target = episode.data['action'][:-1]
    np.savez(args.out / 'predictions.npz', **preds, mask=mask, target=target)
    write_report(args.out, report, plan, preds, target, mask)
    result = verify(args.out, args.weights)
    print(json.dumps(result['mean'], indent=2))


if __name__ == '__main__':
    main()

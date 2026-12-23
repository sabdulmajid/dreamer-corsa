"""Fit matched actors using the locally archived RISE recordings and weights."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

import elements
import numpy as np
import portal

from corsa_env import ROOT
from corsa_learning.common import agent_for, environment
from corsa_learning.demonstrations import sha256
from corsa_learning.fit_visual_actor import extract
from corsa_learning.sequence_data import load_episodes
from scripts.distill.fit_actor import fit
from scripts.distill.fit_world import load_motion

PLAN = ROOT / 'evidence/memory9/plan.json'


def reset_history(episodes):
    """Remove carry and commands only from the input to the feature extractor."""
    return [replace(ep, data={**ep.data, 'is_first': np.ones_like(ep.data['is_first']),
                               'action': np.zeros_like(ep.data['action'])}) for ep in episodes]


def features_by_arm(agent, episodes, weights, seed):
    full = extract(agent, episodes, weights, seed)
    yield 'full', full
    yield 'road', (np.zeros_like(full[0]), *full[1:])
    reset = extract(agent, reset_history(episodes), weights, seed)
    if any(not np.array_equal(a, b) for a, b in zip(full[1:], reset[1:])):
        raise ValueError('Common inputs changed')
    yield 'reset', reset


def prepare(args, spec):
    root = args.world.resolve()
    run = json.loads((root / 'run.json').read_bytes())
    path = root / 'ckpt' / (root / 'ckpt/latest').read_text().strip() / 'agent.pkl'
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != spec['world_sha256']:
        raise ValueError('Expected the archived adapted world')
    camera = args.camera / 'camera.npz'
    settings = json.loads((args.camera / 'camera.json').read_bytes())
    if sha256(camera) != spec['camera_sha256']:
        raise ValueError('Expected the archived 1.00 camera')
    with np.load(camera, allow_pickle=False) as archive:
        weights = dict(archive)
    fast, recorded = load_motion(args.motion)
    env = environment(SimpleNamespace(**run))
    try:
        episodes, imports = load_episodes(run, args.dataset, env.obs_space, 100000)
        if (settings['dataset_manifest_sha256'] != [x['dataset_manifest_sha256'] for x in imports]
                or settings['motion_sha256'] != [x['sha256'] for x in recorded]
                or len(episodes) != 7 or len(fast) != 3):
            raise ValueError('Training split changed')
        cfg = elements.Config.load(root / 'config.yaml').update({'logdir': str(args.out.resolve())})
        portal.setup(ipv6=False)
        agent = agent_for(cfg, env)
    finally:
        env.close()
    saved = pickle.loads(data)  # Only after checking these exact bytes against the pinned hash.
    agent.load(saved)
    if args.pilot:
        return agent, weights, fast[:1], fast[:1], settings
    return agent, weights, episodes + fast, fast, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('world', 'motion', 'camera', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--dataset', type=Path, action='append', required=True)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    spec = json.loads(PLAN.read_bytes())['training']
    args.out.mkdir(parents=True, exist_ok=False)
    agent, weights, episodes, fast, settings = prepare(args, spec)
    controls = np.concatenate([ep.data['action'][:-1] for ep in fast])
    seeds, steps = spec['fit_seeds'], spec['updates']
    if args.pilot:
        seeds, steps = seeds[:1], 100
    base = {k: np.array(agent.params[k]) for k in agent.policy_keys}
    base.update({f'camera/{k}': v for k, v in weights.items()})
    for seed in seeds:
        for arm, features in features_by_arm(agent, episodes, weights, seed):
            print('Training', seed, arm, [x.shape for x in features], flush=True)
            actor, projection, history = fit(agent, features, controls, spec['ceiling_mps'],
                steps, seed, spec['bend_accel'], spec['throttle_gain'])
            bundle = {**base, **actor, 'projection': projection, 'arm': arm, 'seed': seed}
            if not np.isfinite(projection).all():
                raise FloatingPointError('Non-finite projection')
            path = args.out / f'{arm}-{seed}.npz'
            with path.with_suffix('.partial').open('xb') as file:
                np.savez(file, **dict(sorted(bundle.items())))
            path.with_suffix('.partial').rename(path)
            meta = dict(arm=arm, fit_seed=seed, updates=steps, input_rows=len(features[0]),
                        direct_rows=len(controls), plan_sha256=sha256(PLAN), weights_sha256=sha256(path),
                        datasets=settings['dataset_manifest_sha256'], motion=settings['motion_sha256'],
                        history=history)
            path.with_suffix('.json').write_text(json.dumps(meta, allow_nan=False, indent=2) + '\n')
            print('Saved', path, flush=True)


if __name__ == '__main__':
    main()

"""Evaluate the frozen RISE world and calibrate its auxiliary motion readout.

All fits use Motion 02–04 only. The driver and native decoder stay fixed.
This offline study requires the private v0.7 archives. Run verify.py instead
to check the public summaries without any model weights or driving logs.
"""
import argparse
import hashlib
import pickle
from pathlib import Path
from types import SimpleNamespace

import elements
import jax
import numpy as np
import portal

from corsa_learning.common import agent_for, environment, write_json
from corsa_learning.transfer import digest, read
from scripts.distill.fit_probe import forecast, windows
from scripts.distill.fit_world import GROUPS, load_motion
from scripts.limit.motion import SEEDS, build_imaginer, design, fit, learn, rollout
from scripts.forecast8.verify import ROOT, DRIVES, SOURCES, verify


def drift_features(context, previous, commands, base):
    """Estimate accumulated drift from each prefix of the uncorrected rollout."""
    # The initial velocity and yaw rate are observed. Later ones are predicted.
    history = np.concatenate([context[:, -2:], base], axis=1)
    prior = np.concatenate([previous[:, -1:], commands[:, :-1]], axis=1)
    x = design(history[:, 1:-1], history[:, :-2], commands, prior)
    # Leave the first step unchanged, reach full weight at step 17.
    ramp = np.minimum(1., np.arange(commands.shape[1])/16.)[None, :, None]
    return np.concatenate([x, x.cumsum(axis=1)], axis=-1) * ramp


def learn_drift(train, imagine, weights):
    # This is a readout fit on training rollouts, not a control or sensor input.
    obs, prev, cmds, truth = jax.tree.map(
        lambda *xs: np.concatenate(xs), *[windows(ep.data) for ep in train])
    context = obs['proprio']
    z = imagine(obs, prev, cmds, SEEDS[0])
    base = rollout(weights, context, prev, cmds, z)
    return fit(drift_features(context, prev, cmds, base), truth['proprio'] - base)


def errors(y, pred):
    """Absolute errors at each of the 32 future steps, averaged across windows."""
    def difference(key):
        return np.abs(pred[key].astype(np.float64) - y[key])

    speed, yaw = difference('proprio').mean(axis=0).T
    out = dict(speed_kmh=speed*3.6, yaw_rad_s=yaw)
    if 'image' in pred:
        out['rgb_255'] = difference('image').mean(axis=(0, 2, 3, 4))
    return out


def combine(samples):
    result = {}
    for key in samples[0]:
        curve = np.mean([s[key] for s in samples], axis=0)
        if curve.shape != (32,) or not np.isfinite(curve).all():
            raise ValueError('Nonfinite or incomplete forecast')
        result[key] = curve.round(8).tolist()
    return result


def measure(data, predict, imagine, weights, correction, private_path):
    obs, prev, cmds, truth = windows(data)
    context = obs['proprio']
    hold = {k: v[:, -1:] for k, v in obs.items()}
    scores = {'repeat': [errors(truth, hold)]}
    saved = {}
    for seed in SEEDS:
        native = predict(obs, prev, cmds, seed)
        z = imagine(obs, prev, cmds, seed)
        base = rollout(weights, context, prev, cmds, z)
        calibrated = base + drift_features(context, prev, cmds, base) @ correction
        for name, estimate in [('native', native), ('motion', dict(proprio=base)),
                               ('calibrated', dict(proprio=calibrated))]:
            scores.setdefault(name, []).append(errors(truth, estimate))
            saved[f'{name}_{seed}'] = estimate['proprio']
        # A digest permits checking regeneration without duplicating the RGB recordings.
        saved[f'image_hash_{seed}'] = hashlib.sha256(native['image'].tobytes()).hexdigest()
    np.savez(private_path, **saved)
    return dict(windows=len(cmds), discarded=len(data['image']) % 64,
                per_step_mae={k: combine(v) for k, v in scores.items()})


def restore(folder, output, inputs):
    cfg = elements.Config.load(folder.resolve()/'config.yaml').update({
        'logdir': str(output.resolve()), 'jax.platform': 'cpu', 'jax.prealloc': False})
    meta = read(folder/'summary.json')
    path = folder/'ckpt'/(folder/'ckpt/latest').read_text().strip()/'agent.pkl'
    expected = read(ROOT/'evidence/distill/probe.json')['after']['checkpoint_sha256']
    checkpoint = path.read_bytes()
    if (meta['stage_type'] != 'rise_motion_dynamics' or meta['data'] != inputs or
            meta['checkpoint_sha256'] != expected or
            hashlib.sha256(checkpoint).hexdigest() != expected):
        raise ValueError('Expected the original adapted world and training archive hashes')
    portal.setup(ipv6=False)
    env = environment(SimpleNamespace(**read(folder/'run.json')))
    try:
        agent = agent_for(cfg, env)
    finally:
        env.close()
    # Only the trusted local checkpoint pinned above may reach this line.
    agent.load(pickle.loads(checkpoint))
    params = {k: v for k, v in agent.params.items() if k.startswith(GROUPS)}
    native = forecast(agent.model)

    def predict(obs, prev, cmds, seed):
        rng = np.random.SeedSequence(seed).generate_state(2)
        return jax.device_get(native(params, *jax.device_put((obs, prev, cmds, rng))))

    return predict, build_imaginer(agent), expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('world', 'motion', 'out', *DRIVES):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    train, inputs = load_motion(args.motion)
    predict, imagine, world = restore(args.world, args.out, inputs)
    weights, count = learn(train, imagine)
    base = weights['augmented']
    correction = learn_drift(train, imagine, base)
    np.savez(args.out/'readout.npz', motion=base, drift=correction)
    report = dict(world_sha256=world, readout_sha256=digest(args.out/'readout.npz'),
                  sources={p: digest(ROOT/p) for p in SOURCES},
                  fit_archives=[r['sha256'] for r in inputs], fit_windows=count,
                  seeds=list(SEEDS), dt_ms=40, observed=32, predicted=32, recordings={})

    def record(name, data, sha):
        result = measure(data, predict, imagine, base, correction, args.out/(name+'.npz'))
        report['recordings'][name] = dict(sha256=sha, **result)
        print(name, {k: round(np.mean(v['speed_kmh']), 3)
                     for k, v in result['per_step_mae'].items()}, flush=True)

    (probe,), (source,) = load_motion(args.motion, probe=True)
    record('motion01', probe.data, source['sha256'])
    for name, proof in DRIVES.items():
        episode = getattr(args, name.replace('-', '_'))
        sha = digest(episode)
        if sha != read(ROOT/proof)['episodes'][0]['files_sha256']['trajectory.npz']:
            raise ValueError('Unexpected RISE trajectory for '+name)
        with np.load(episode, allow_pickle=False) as data:
            record(name, {k: data[k] for k in ('image', 'proprio', 'action')}, sha)
    verify(report)
    write_json(args.out/'results.json', report)


if __name__ == '__main__':
    main()

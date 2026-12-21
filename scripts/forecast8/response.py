"""Follow-up motion readout and matched pedal interventions on the saved RISE lap."""
import argparse
from pathlib import Path

import jax
import numpy as np

from corsa_learning.common import write_json
from corsa_learning.transfer import digest, read
from scripts.distill.fit_probe import windows
from scripts.distill.fit_world import load_motion
from scripts.limit.motion import SEEDS, design, fit, rollout
from scripts.forecast8.run import restore, combine, errors
from scripts.forecast8.verify import ROOT, DRIVES

CHECKS = {'balanced': 'a', 'late-brake': 'b', 'attack': 'c'}
ORIGINS = [282, 1150, 1200, 2250]
PULSES = [0., -.35, .35]


def features(now, older, action, prior):
    """Allow throttle response to depend on speed and recent pedal changes."""
    x = design(now, older, action, prior)
    v, pedal = now[..., 0], action[..., 1]
    gas, brake = np.maximum(pedal, 0), np.maximum(-pedal, 0)
    change = pedal - prior[..., 1]
    bands = (np.arange(10, 90, 10) - v[..., None]) / 10
    thrust = np.exp(-.5 * bands**2) * gas[..., None]
    transient = np.stack([gas**2, brake**2, np.abs(change), change*v/60,
                          change*gas, change*brake], axis=-1)
    return np.concatenate([x, thrust, transient], axis=-1)


def fit_response(train, imagine):
    obs, prev, cmds, y = jax.tree.map(
        lambda *xs: np.concatenate(xs), *[windows(ep.data) for ep in train])
    h = np.concatenate([obs['proprio'][:, -2:], y['proprio']], axis=1)
    prior = np.concatenate([prev[:, -1:], cmds[:, :-1]], axis=1)
    x = features(h[:, 1:-1], h[:, :-2], cmds, prior)
    return fit(x, np.diff(h[:, 1:], axis=1), imagine(obs, prev, cmds, SEEDS[0]))


def response(weights, context, prev, cmds, z):
    now, older, prior = context[:, -1], context[:, -2], prev[:, -1]
    output = []
    for i, action in enumerate(cmds.swapaxes(0, 1)):
        x = features(now, older, action, prior)
        delta = np.concatenate([x, z[:, i]*.005], axis=1) @ weights
        older, now, prior = now, now+delta, action
        output.append(now)
    return np.stack(output, axis=1)


def estimates(obs, prev, cmds, models):
    predict, imagine, original, refit = models
    out = {'motion': [], 'response': []}
    if predict:
        out['native'] = []
    for seed in SEEDS:
        z = imagine(obs, prev, cmds, seed)
        for key, fn, weights in [('motion', rollout, original), ('response', response, refit)]:
            out[key].append(fn(weights, obs['proprio'], prev, cmds, z))
        if predict:
            out['native'].append(predict(obs, prev, cmds, seed)['proprio'])
    return {k: np.stack(v) for k, v in out.items()}


def branch_arrays(data, physics):
    proof = read(ROOT/DRIVES['speed-adjusted'])['episodes'][0]
    if (physics['sha'] != proof['files_sha256']['states.json'] or physics['pulse'] != 8 or
            physics['horizon'] != 32 or len(physics['results']) != 12):
        raise ValueError('Wrong branch protocol')
    history = np.array(ORIGINS)[:, None] + np.arange(-31, 1)
    obs = {k: data[k][history] for k in ('proprio', 'image')}
    prev = np.zeros((len(history), 32, 2), np.float32)
    prev[:, 1:] = data['action'][history[:, :-1]]
    future = history[:, -1:] + np.arange(32)
    cmds = np.repeat(data['action'][future][None, ...], 3, axis=0)
    truth = np.empty((3, len(ORIGINS), 32, 2))
    for i, start in enumerate(ORIGINS):
        for j, shift in enumerate(PULSES):
            row = physics['results'][3*i+j]
            if (row['origin'] != start or row['offset'] != shift or
                    not (0 <= row['maxSpeed'] < 1e-5 and 0 <= row['maxYaw'] < 1e-5)):
                raise ValueError('Invalid physics replay')
            pedal = cmds[j, i, :8, 1]
            pedal[:] = np.clip(pedal.astype(np.float64)+shift, -1, 1)
            np.testing.assert_array_equal(cmds[j, i], row['commands'])
            truth[j, i] = row['motion']
    np.testing.assert_allclose(truth[0], data['proprio'][future+1], atol=1e-5, rtol=0)
    return obs, prev, cmds, truth


def interventions(data, physics, models, folder):
    obs, prev, cmds, truth = branch_arrays(data, physics)
    # Match the random draws and context across the three command sequences.
    paths = [estimates(obs, prev, c, models) for c in cmds]
    values = {k: np.stack([p[k] for p in paths], axis=1) for k in paths[0]}
    np.savez(folder/'paired.npz', truth=truth, commands=cmds, **values)
    effect = (truth[1:] - truth[0]) * [3.6, 1.]
    delta = {k: (v[:, 1:] - v[:, :1]) * [3.6, 1.] for k, v in values.items()}
    delta['unchanged'] = np.zeros_like(delta['native'])
    # Average absolute errors after differencing, not the error of a mean prediction.
    mae = {k: np.abs(v-effect).mean(axis=(0, 1, 2)).round(8).tolist() for k, v in delta.items()}
    examples = []
    for i, origin in enumerate(ORIGINS):
        for j, offset in enumerate(PULSES[1:]):
            example = dict(origin=origin, offset=offset)
            for h in (8, 32):
                example[str(h)] = dict(physics=round(float(effect[j, i, h-1, 0]), 6),
                    **{k: round(float(v[:, j, i, h-1, 0].mean()), 6) for k, v in delta.items()})
            examples.append(example)
    return dict(states_sha256=physics['sha'], max_speed_error_mps=max(x['maxSpeed'] for x in physics['results']),
                max_yaw_error_rad_s=max(x['maxYaw'] for x in physics['results']),
                effect_mae_kmh_rad_s=mae, speed_effects_kmh=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('world', 'motion', 'out', 'previous', 'branches', 'speed-adjusted', *CHECKS):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    train, inputs = load_motion(args.motion)
    predict, imagine, world = restore(args.world, args.out, inputs)
    prior = read(ROOT/'evidence/forecast8/results.json')
    if digest(args.previous) != prior['readout_sha256'] or prior['world_sha256'] != world:
        raise ValueError('Wrong initial readout')
    with np.load(args.previous, allow_pickle=False) as f:
        original = f['motion']
    refit = fit_response(train, imagine)
    np.save(args.out/'response.npy', refit, allow_pickle=False)
    report = dict(world_sha256=world, implementation_sha256=digest(__file__),
                  physics_sha256=digest(ROOT/'scripts/pace/physics.ts'),
                  replay_sha256=digest(ROOT/'scripts/forecast8/branch.ts'),
                  fit_archives=[x['sha256'] for x in inputs], seeds=list(SEEDS),
                  readout_sha256=digest(args.out/'response.npy'), recordings={})

    def measure(name, data, sha):
        obs, prev, cmds, y = windows(data)
        preds = estimates(obs, prev, cmds, (None, imagine, original, refit))
        np.savez(args.out/(name+'.npz'), **preds)
        scores = {k: combine([errors(y, dict(proprio=p)) for p in v]) for k, v in preds.items()}
        print(name, {k: round(np.mean(v['speed_kmh']), 4) for k, v in scores.items()}, flush=True)
        report['recordings'][name] = dict(sha256=sha, windows=len(cmds), per_step_mae=scores)

    (probe,), (entry,) = load_motion(args.motion, probe=True)
    measure('motion01', probe.data, entry['sha256'])
    for name in ('speed-adjusted', *CHECKS):
        audit = DRIVES[name] if name in DRIVES else f'evidence/limit/{CHECKS[name]}/audit.json'
        path = getattr(args, name.replace('-', '_'))
        sha = digest(path)
        if sha != read(ROOT/audit)['episodes'][0]['files_sha256']['trajectory.npz']:
            raise ValueError('Wrong episode')
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in ('proprio', 'action', 'image')}
        measure(name, data, sha)
        if name == 'speed-adjusted':
            report['branches'] = interventions(data, read(args.branches),
                (predict, imagine, original, refit), args.out)
    write_json(args.out/'response.json', report)


if __name__ == '__main__':
    main()

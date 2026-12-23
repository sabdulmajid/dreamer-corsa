"""Exploratory Motion 01 replay. Cross the two image paths without refitting.

By default audit the public aggregates using only Python's standard library.
Measurement also needs the original training archives, replay and CPU ML environment.
"""
import argparse
import hashlib
import json
from math import isclose
from pathlib import Path

if __package__:
    from .verify import EVIDENCE, PLAN, ROOT, check, digest, read, verify
else:
    from verify import EVIDENCE, PLAN, ROOT, check, digest, read, verify

# Each tuple selects Dreamer state, bend estimate and target speed, in that order.
# 0 uses normal RGB. 1 uses the same recording with intermittent black frames.
PATHS = {
    'clean': (0, 0, 0), 'camera_black': (0, 1, 1),
    'state_black': (1, 0, 0), 'both_black': (1, 1, 1),
    'speed_black': (0, 0, 1), 'bend_black': (0, 1, 0),
}
COLUMNS = ['brake_negative', 'brake_at_least_0.99', 'brake_steer_mae', 'brake_pedal_mae',
           'window_steer_mae', 'window_pedal_mae']
SOURCES = ('scripts/memory9/swap.py', 'scripts/memory9/score.py', 'scripts/memory9/train.py',
           'scripts/memory9/policy.py', 'python/corsa_learning/fit_visual_actor.py',
           'python/corsa_learning/visual_actor.py', 'scripts/distill/fit_world.py')


def sources():
    replay = read(EVIDENCE / 'replay.json')
    return dict(replay=digest(EVIDENCE / 'replay.json'), motion01=replay['probe_sha256'],
                predictions=replay['predictions_sha256'], plan=digest(PLAN),
                code={p: digest(ROOT / p) for p in SOURCES})


def table_hash(rows):
    canonical = json.dumps(rows, sort_keys=True, allow_nan=False, separators=(',', ':'))
    return hashlib.sha256(canonical.encode()).hexdigest()


def audit(report):
    """Check endpoints against the public block sums and audit the crossover table.

    Mixed-path values require the original inputs to regenerate independently.
    """
    scores = verify()
    brakes = scores['posthoc_brakes']
    n = brakes['window_brakes']
    check(report['source_sha256'] == sources(), 'Sources changed')
    check(report['columns'] == COLUMNS and report['posterior_seed'] == read(PLAN)['replay']['posterior_seed'],
          'Measurement definition')
    check(report['braking_rows'] == n == 42 and report['window_rows'] == scores['window_frames'] == 312,
          'Unexpected subset')
    rows = report['per_fit']
    check(report['table_sha256'] == table_hash(rows), 'Changed table')
    check(rows.keys() == scores['per_fit'].keys(), 'Wrong fit set')
    for name, cases in rows.items():
        check(cases.keys() == PATHS.keys(), 'Missing swap condition')
        for row in cases.values():
            negative, high, *errors = row
            check(len(row) == len(COLUMNS) and type(negative) is type(high) is int
                  and 0 <= negative <= n and 0 <= high <= n - negative, 'Pedal counts')
            check(all(0 <= x <= 2 for x in errors) and errors[1] >= .99 * high / n - 1e-8,
                  'Command error bounds')
        prior = brakes['per_fit'][name]
        check(cases['clean'][0] == prior['clean_hits'] and
              cases['both_black'][:2] == [prior['black_hits'], prior['black_high_brake']],
              'Replay brake totals')
        endpoint_mae = cases['clean'][-2:] + cases['both_black'][-2:]
        check(all(isclose(x, y, abs_tol=1e-8) for x, y in
                  zip(endpoint_mae, scores['per_fit'][name][2:], strict=True)), 'Replay window MAE')
        if name.startswith('road-'):
            check(cases['clean'] == cases['state_black'] and
                  cases['camera_black'] == cases['both_black'], 'Road control changed')
    return rows


def measure(args):
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    import numpy as np
    import portal
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace

    from corsa_env.env import CorsaEnv
    from corsa_learning.common import agent_for, configuration
    from corsa_learning.visual_actor import actor_input
    from scripts.distill.fit_world import load_motion
    from scripts.memory9.policy import load_arm
    from scripts.memory9.score import blackout, read_fits
    from scripts.memory9.train import features_by_arm

    plan = read(PLAN)
    spec = plan['replay']
    source = sources()
    verify(weights=args.weights, reference=args.reference)
    check(digest(args.predictions) == source['predictions'], 'Replay archive changed')
    fits, meta = read_fits(args.weights, args.reference, plan)
    original = read(EVIDENCE / 'replay.json')
    check(all(meta[key] == original[key] for key in meta), 'Fit or runtime mismatch')
    (episode,), (entry,) = load_motion(args.motion, probe=True)
    check(entry['sha256'] == source['motion01'], 'Expected Motion 01')
    dark, mask = blackout(episode, spec['block_length'], spec['black_frames'])
    check(all(dark.data[k] is v for k, v in episode.data.items() if k != 'image'),
          'Changed a non-image input')
    target = episode.data['action'][:-1]
    braking = mask & (target[:, 1] < 0)

    def metrics(pred):
        check(pred.shape == target.shape and np.all(np.abs(pred) <= 1), 'Invalid commands')
        pedal = pred[braking, 1]
        err = np.abs(pred.astype(np.float64) - target)
        return [int((pedal < 0).sum()), int((pedal >= .99).sum()),
                *err[braking].mean(0).round(8).tolist(), *err[mask].mean(0).round(8).tolist()]

    portal.setup(ipv6=False)
    rows = {}
    with TemporaryDirectory() as temp, np.load(args.predictions, allow_pickle=False) as saved:
        np.testing.assert_array_equal(mask, saved['mask'])
        np.testing.assert_array_equal(target, saved['target'])
        env = CorsaEnv(backend='mock')
        cfg = configuration(SimpleNamespace(logdir=Path(temp), model='size1m', seed=0,
                                            platform='cpu', batch_size=8, batch_length=64))
        try:
            agent = agent_for(cfg, env)
        finally:
            env.close()
        policy = load_arm(agent, args.weights / 'full-367.npz')
        pure = nj.pure(lambda x: agent.model.pol(x, bdims=1)['action'].pred())

        @jax.jit
        def mean(params, projection, features):
            x = actor_input(*features, projection)
            return jnp.clip(pure(params, x, seed=0, create=False, modify=False)[1], -1., 1.)

        # Extract both complete histories first. Swaps happen only at the actor input.
        streams = [features_by_arm(agent, [ep], policy.adapter['camera'], spec['posterior_seed'])
                   for ep in (episode, dark)]
        for (arm, clean), (other, black) in zip(*streams, strict=True):
            check(arm == other, 'Input pairing')
            state, camera, motion = zip(clean, black)
            np.testing.assert_array_equal(motion[0], motion[1])
            np.testing.assert_array_equal(camera[0][~mask], camera[1][~mask])
            for (seed, name), actor in fits.items():
                if arm != name:
                    continue
                key = f'{arm}-{seed}'
                params = {k: v for k, v in actor.items() if k.startswith('pol/')}
                outputs = {}
                for condition, (s, bend, speed) in PATHS.items():
                    # Swap the two raw estimates before actor_input computes the
                    # speed error, clips it and projects all six visual inputs.
                    estimates = np.column_stack((camera[bend][:, 0], camera[speed][:, 1]))
                    features = (state[s], estimates, motion[0])
                    pred = mean(*jax.device_put((params, actor['projection'], features)))
                    outputs[condition] = np.asarray(jax.device_get(pred))
                np.testing.assert_array_equal(outputs['clean'], saved[key + '-clean'])
                np.testing.assert_array_equal(outputs['both_black'], saved[key + '-black'])
                for condition in ('camera_black', 'speed_black', 'bend_black'):
                    np.testing.assert_array_equal(outputs[condition][~mask], outputs['clean'][~mask])
                if arm == 'road':
                    np.testing.assert_array_equal(outputs['clean'], outputs['state_black'])
                    np.testing.assert_array_equal(outputs['camera_black'], outputs['both_black'])
                rows[key] = {k: metrics(pred) for k, pred in outputs.items()}

    return dict(design='Exploratory post-hoc swap at the actor input on the Motion 01 replay.',
                conditions='camera_black uses both road estimates from black RGB. state_black uses '
                           'the Dreamer state from intermittent black RGB. both_black combines both. '
                           'speed_black and bend_black replace only the target speed or bend estimate '
                           'respectively, keeping the Dreamer state clean. All use recorded motion.',
                subset='Window rows are the scheduled blackouts. Braking rows have teacher pedal < 0.',
                source_sha256=source, posterior_seed=spec['posterior_seed'],
                braking_rows=int(braking.sum()), window_rows=int(mask.sum()),
                columns=COLUMNS, table_sha256=table_hash(rows), per_fit=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=EVIDENCE / 'swap.json')
    parser.add_argument('--measure', action='store_true', help='Create a new report from private inputs')
    inputs = ('weights', 'reference', 'motion', 'predictions')
    for key in inputs:
        parser.add_argument('--' + key, type=Path)
    args = parser.parse_args()
    if any(bool(getattr(args, k)) != args.measure for k in inputs):
        parser.error('--measure requires --weights --reference --motion --predictions together')
    if args.measure and args.report.exists():
        parser.error('Use a new path for --report')
    report = measure(args) if args.measure else read(args.report)
    rows = audit(report)
    if args.measure:
        with args.report.open('x') as out:
            out.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('Verified replay endpoints, table digest and road control for', len(rows), 'fits.')
    print('Teacher-braking rows per fit:', report['braking_rows'])
    print('Fit and negative pedal counts:', *PATHS)
    for fit, cases in rows.items():
        print(fit, *(cases[k][0] for k in PATHS))


if __name__ == '__main__':
    main()

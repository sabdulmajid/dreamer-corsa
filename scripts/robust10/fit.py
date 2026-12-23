"""Fit paired causal road forecasts on Motion 02 to 04 only, with a fixed update budget."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import portal

from corsa_env.env import CorsaEnv
from corsa_learning.common import agent_for, configuration
from corsa_learning.fit_visual_actor import extract
from scripts.distill.fit_world import load_motion
from scripts.memory9.policy import load_arm
from scripts.memory9.verify import ROOT, check, digest, read
from scripts.robust10.model import HORIZON, RSSM, SCALE, SHAPES, inputs, predict

SEED = 810
UPDATES = 3000
BATCH = 128


def features(path, motion_dir, out):
    source = read(ROOT / 'evidence/memory9/replay.json')
    check(path.stem == 'full-367' and digest(path) == source['weights_sha256'][path.stem],
          'Use the original recurrent fit')
    episodes, traces = load_motion(motion_dir)
    check([e['sha256'] for e in traces] == source['motion'] and len(episodes) == 3,
          'Motion training split changed')
    portal.setup(ipv6=False)
    env = CorsaEnv(backend='mock')
    cfg = configuration(SimpleNamespace(model='size1m', logdir=out.resolve(), seed=1,
                                        platform='cpu', batch_size=8, batch_length=64))
    agent = agent_for(cfg, env)
    env.close()
    base = load_arm(agent, path)
    lat, est, mot = extract(agent, episodes, base.adapter['camera'], seed=SEED)
    bounds = np.cumsum([len(e.data['action']) - 1 for e in episodes])
    return lat, est, mot, bounds


def examples(lat, est, mot, bounds):
    """Every anchor has a full forecast horizon within one continuous recording."""
    if bounds[-1] != len(lat) or len(lat) != len(est) or len(lat) != len(mot):
        raise ValueError('Trajectory length mismatch')
    ranges = zip([0, *bounds[:-1]], bounds, strict=True)
    anchors = np.concatenate([np.arange(start, end-HORIZON) for start, end in ranges])
    future = anchors[:, None] + np.arange(1, HORIZON + 1)
    target = (est[future] - est[anchors, None]) / SCALE
    return (lat[anchors, :RSSM], est[anchors], mot[anchors]), target


def initialize():
    rng = np.random.default_rng(SEED)
    params = {}
    for k, shape in SHAPES.items():
        gain = dict(w1=.24, w2=.15, w3=.03).get(k, 0.)
        params[k] = rng.normal(0., gain, size=shape).astype(np.float32)
    return params


def fit(x, target, steps):
    """Fit both arms with the same starting weights, sampled batches and target labels."""
    params = jax.device_put(initialize())
    optimizer = optax.adamw(optax.cosine_decay_schedule(.002, steps, alpha=.15), weight_decay=.001)
    state = optimizer.init(params)
    x, target = jax.device_put((x, target))

    def objective(weights, features, labels):
        diff = predict(weights, features) - labels
        return jnp.sqrt(diff ** 2 + .0025).mean()

    @jax.jit
    def update(params, state, features, labels):
        loss, grads = jax.value_and_grad(objective)(params, features, labels)
        delta, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, delta), state, loss

    log = []
    rng = np.random.default_rng(SEED)
    for i in range(steps):
        indices = rng.integers(len(target), size=BATCH, dtype=np.int32)
        params, state, loss = update(params, state, x[indices], target[indices])
        if i == 0 or (i+1) % 1000 == 0 or i == steps-1:
            log.append([i+1, float(loss)])
    return jax.device_get(params), log


def train(raw, steps):
    (latent, road, motion), y = examples(*raw)
    log = {}
    tensors = {}
    for name in ('anchor', 'memory'):
        x = inputs(road, motion, latent, name == 'memory')
        params, log[name] = fit(x, y, steps)
        tensors.update({f'{name}/{k}': v for k, v in params.items()})
    check(all(np.isfinite(p).all() for p in tensors.values()), 'Nonfinite repair tensor')
    return tensors, dict(seed=SEED, batch=BATCH, updates=steps, horizon=HORIZON, anchors=len(y),
                         training_rows=int(raw[-1][-1]), batch_loss=log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'motion', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    raw = features(args.base, args.motion, args.out)
    with jax.transfer_guard("allow"):
        tensors, report = train(raw, 10 if args.pilot else UPDATES)
    archive = args.out / 'robust-v1.npz'
    with archive.open('xb') as out:
        np.savez(out, **dict(sorted(tensors.items())))
    source = read(ROOT / 'evidence/memory9/replay.json')
    report.update(method='paired supervised residual forecasts of frozen clean camera features',
                  weights_sha256=digest(archive), base_sha256=digest(args.base),
                  motion_sha256=source['motion'], jax=jax.__version__, numpy=np.__version__,
                  fit_sha256=digest(Path(__file__)), model_sha256=digest(Path(__file__).with_name('model.py')))
    with (args.out / 'fit.json').open('x') as out:
        out.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()

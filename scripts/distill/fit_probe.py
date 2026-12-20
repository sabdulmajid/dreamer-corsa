"""Measure native Dreamer forecasts on one excluded RISE motion episode."""
import argparse
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import portal

from corsa_learning.common import agent_for, environment, write_json
from corsa_learning.evaluate import checkpoint_digest
from scripts.distill.fit_world import GROUPS, load_motion


def windows(data):
    """Use disjoint 64-observation windows. Reset history at each window."""
    count = len(data['image']) // 64
    if not count:
        raise ValueError('Insufficient probe observations')
    times = np.arange(count * 64).reshape(count, 64)
    context, future = times[:, :32], times[:, 32:]
    observed = {k: data[k][context] for k in ('image', 'proprio')}
    truth = {k: data[k][future] for k in ('image', 'proprio')}
    previous = np.zeros((count, 32, 2), np.float32)
    previous[:, 1:] = data['action'][context[:, :-1]]
    commands = data['action'][future-1]
    return observed, previous, commands, truth


def physical_motion(prediction, symlog):
    # Upstream MSE.pred returns the training coordinate even with a squash.
    # Invert symlog before comparing with physical units.
    if symlog:
        return jnp.sign(prediction) * jnp.expm1(jnp.abs(prediction))
    return prediction


def forecast(model):
    def forward(observed, previous, commands):
        count = previous.shape[0]
        reset = jnp.zeros((count, 32), bool).at[:,0].set(True)
        _, _, tokens = model.enc({}, observed, reset, training=False)
        carry, _, _ = model.dyn.observe(model.dyn.initial(count), tokens,
            {'action':previous}, reset, training=False)
        _, features, _ = model.dyn.imagine(carry, {'action':commands}, 32, training=False)
        _, _, predicted = model.dec({}, features, jnp.zeros_like(reset), training=False)
        return dict(image=jnp.clip(predicted['image'].pred()*255., 0, 255).astype(jnp.uint8),
                    proprio=physical_motion(predicted['proprio'].pred(), model.dec.symlog))

    pure = nj.pure(forward)

    @jax.jit
    def predict(params, obs, prev, commands, seed):
        _, result, _, modified, created = pure(params, obs, prev, commands,
            seed=seed, create=False, modify=True, track=True)
        if modified or created:
            raise RuntimeError('Unexpected parameter writes during probe')
        return result
    return predict


def metrics(truth, estimate):
    pixels = np.abs(truth['image'].astype(np.float32)-estimate['image']).mean((0,2,3,4))
    state = np.abs(truth['proprio'] - estimate['proprio']).mean(0)
    return np.stack((pixels, state[:,0]*3.6, state[:,1]), axis=1)


def summary(samples):
    values = np.mean(samples, axis=0)
    labels = ('rgb_mae_0_255','speed_mae_kmh','yaw_rate_mae_rad_s')
    def report(x):
        return {k: float(r) for k,r in zip(labels, x, strict=True)}
    return dict(mean=report(values.mean(0)), steps={str(i):report(values[i-1]) for i in (1,8,16,32)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', type=Path, required=True)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    (episode,), (entry,) = load_motion(args.motion, probe=True)
    obs, prev, action, truth = windows(episode.data)
    config = elements.Config.load(args.after.resolve()/'config.yaml')
    source = json.loads((args.after/'summary.json').read_bytes())
    if (source['stage_type'] != 'rise_motion_dynamics'
            or entry['sha256'] in {d['sha256'] for d in source['data']}):
        raise ValueError('Expected a new episode for the adaptation stage')
    portal.setup(ipv6=False)
    env = environment(SimpleNamespace(**json.loads((args.after/'run.json').read_bytes())))
    agent = agent_for(config,env)
    env.close()
    predict = forecast(agent.model)
    seeds = [678, 679, 680]
    report = dict(track='rwanda_official_short', split='train', episode=entry['file'],
        archive_sha256=entry['sha256'], windows=len(prev), seeds=seeds, step_seconds=.04,
        scope='Offline test of dynamics on an excluded recording of the training circuit. No new venue.',
        protocol='Consecutive non-overlapping 64-frame blocks. Zero initial state, 32 observed steps, '
            '32 predicted steps conditioned on recorded commands. Both models share posterior seeds. '
            'Each prediction uses no future image or speed input. Discard the final incomplete block.',
        windows_start_steps=list(range(0,len(prev)*64,64)),
        repeat_last=summary([metrics(truth,{k:v[:, -1:] for k,v in obs.items()})]))
    obs,prev,action = jax.device_put((obs,prev,action))
    for key, directory, expected in [('before',args.before,source['source_checkpoint_sha256']),
                                      ('after',args.after,source['checkpoint_sha256'])]:
        path = directory/'ckpt'/(directory/'ckpt/latest').read_text().strip()
        if checkpoint_digest(path)!=expected:
            raise ValueError('Checkpoint changed')
        with (path/'agent.pkl').open('rb') as stream:
            agent.load(pickle.load(stream))
        params = {name:v for name,v in agent.params.items() if name.startswith(GROUPS)}
        scores = []
        for seed in seeds:
            rng = jax.device_put(np.random.SeedSequence(seed).generate_state(2))
            scores.append(metrics(truth, jax.device_get(predict(params, obs, prev, action, rng))))
        report[key] = dict(checkpoint_sha256=expected, **summary(scores))
        print(key, report[key]['mean'], flush=True)
    write_json(args.output, report)


if __name__ == '__main__':
    main()

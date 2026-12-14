"""Compare actor outputs on saved RISE inputs with different features removed.

This post-hoc test never drives the game. A change in the mean command indicates
input sensitivity. It cannot measure changes in lap performance.
"""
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

from corsa_env.game import GAME_TRACK
from corsa_learning.common import agent_for, environment, write_json
from corsa_learning.demonstrations import sha256
from corsa_learning.evaluate import checkpoint_digest
from corsa_learning.visual_actor import actor_input, camera, validate_adapter, VARIANT


def differences(actual, baseline):
    error = np.abs(actual.astype(np.float64) - baseline)
    return {'mean_absolute_delta': error.mean(0).tolist(),
            'p95_absolute_delta': np.quantile(error, .95, axis=0).tolist(),
            'max_absolute_delta': error.max(0).tolist()}


def assess(root, episode, platform):
    root, episode = root.resolve(), episode.resolve()
    record = json.loads((episode.parent / 'evaluation.json').read_bytes())
    result = json.loads((episode / 'result.json').read_bytes())
    path = root / 'ckpt' / (root / 'ckpt/latest').read_text().strip()
    digest = checkpoint_digest(path)
    run = json.loads((root / 'run.json').read_bytes())
    if (record['checkpoint_sha256'] != digest or record['checkpoint_id'] != path.name
            or record.get('visual_actor_variant') != VARIANT or run.get('visual_actor_variant') != VARIANT
            or record.get('teacher_enabled') is not False or record.get('training_writes') is not False
            or record['backend'] != 'game' or record['action_readout'] != 'mean'
            or result['track_id'] != GAME_TRACK or result['game_evaluation_profile'] != 'training'
            or result != record['evaluation'][result['episode']]):
        raise ValueError('Expected this frozen visual actor on RISE')
    data_path = episode / 'trajectory.npz'
    with np.load(data_path, allow_pickle=False) as archive:
        data = {k: archive[k][:-1] for k in ('image', 'proprio', 'action', 'dyn/deter', 'dyn/stoch')}
    count = len(data['action'])
    if count != result['steps'] or not count:
        raise ValueError('Expected the executed portion of a complete RISE trajectory')
    cfg = elements.Config.load(root / 'config.yaml').update({'jax.platform': platform, 'jax.prealloc': False})
    if platform == 'cpu':
        cfg = cfg.update({'jax.compute_dtype': 'float32'})
    portal.setup(ipv6=False)
    env = environment(SimpleNamespace(**run))
    agent = agent_for(cfg, env)
    env.close()
    with (path / 'agent.pkl').open('rb') as stream:
        saved = pickle.load(stream)
    agent.load(saved)
    adapter = saved['visual_adapter']
    weights = {k: v for k, v in agent.params.items() if k.startswith('pol/')}
    validate_adapter(adapter, weights['pol/mlp/linear0/kernel'].shape[0])
    proj, cnn = jax.device_put((adapter['projection'], adapter['camera']))
    model = agent.model

    def mean(x):
        return model.pol(x, bdims=1)['action'].pred().astype(jnp.float32)

    pure = nj.pure(mean)

    @jax.jit
    def compare(weights, projection, cnn, batch):
        x = model.feat2tensor({'deter': batch['dyn/deter'], 'stoch': batch['dyn/stoch']})
        estimate = camera(cnn, batch['image'])
        def predict(state, vision, projection):
            inp = actor_input(state, vision, batch['proprio'], projection)
            return pure(weights, inp, seed=0, create=False, modify=False)[1]

        return {
            'reconstructed': predict(x, estimate, projection),
            'no_recurrent_state': predict(jnp.zeros_like(x), estimate, projection),
            'neutral_visual_estimate': predict(x, jnp.zeros_like(estimate), projection),
            'no_continuous_skip': predict(x, estimate, jnp.zeros_like(projection)),
        }

    parts = []
    for start in range(0, count, 128):
        indexes = np.minimum(np.arange(start, start + 128), count - 1)
        batch = jax.device_put({k: v[indexes] for k, v in data.items() if k != 'action'})
        parts.append(jax.device_get(compare(weights, proj, cnn, batch)))
    combined = {key: np.concatenate([part[key] for part in parts])[:count] for key in parts[0]}
    baseline = combined.pop('reconstructed')
    full_error = differences(baseline, data['action'])
    if max(full_error['max_absolute_delta']) > (.0001 if platform == 'cpu' else .02):
        raise ValueError('Batched actor does not reproduce the logged means at this precision')
    return {'kind': 'offline_actor_input_sensitivity', 'checkpoint_sha256': digest,
        'trajectory_sha256': sha256(data_path), 'actions': count, 'platform': platform,
        'order': ['steering', 'signed_pedal'], 'action_range': [-1, 1],
        'batched_reconstruction_vs_recorded': full_error,
        'input_changes_vs_batched_reconstruction': {k: differences(v, baseline) for k, v in combined.items()},
        'neutral_visual_estimate': 'Straight road and nominal speed demand. Current motion is retained.',
        'no_continuous_skip': 'Remove camera and direct motion projection. Keep the normalized recurrent state.',
        'no_recurrent_state': 'Remove the full RSSM contribution. Keep the visual and motion projection.',
        'interpretation': 'Same recorded observations throughout. Measures single-step sensitivity only. No alternate laps were driven.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--episode', type=Path, required=True)
    p.add_argument('--platform', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    write_json(args.output, assess(args.run, args.episode, args.platform))

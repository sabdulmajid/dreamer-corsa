"""Measure a trained visual actor's speed and steering feedback on saved inputs.

This is a one-step sensitivity test. It does not simulate a new lap. Each
comparison fixes the recorded image and Dreamer posterior and varies only the
speed or yaw-rate input to the learned projection.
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


def responses(predicted):
    """All denominators include saturated actuators and unchanged decisions."""
    speed = predicted['faster'][:, 1] - predicted['slower'][:, 1]
    yaw = predicted['rightward'][:, 0] - predicted['leftward'][:, 0]
    if not len(speed) or any(not np.isfinite(row).all() for row in predicted.values()):
        raise ValueError('Missing or nonfinite feedback')
    return {
        'count': len(speed),
        'mean_pedal_difference_faster_minus_slower': float(speed.mean()),
        'fraction_lower_pedal_at_higher_speed': float(np.mean(speed < 0.)),
        'fraction_braking_faster': float(np.mean(predicted['faster'][:, 1] < 0.)),
        'fraction_braking_slower': float(np.mean(predicted['slower'][:, 1] < 0.)),
        'mean_steer_difference_rightward_minus_leftward': float(yaw.mean()),
        'fraction_less_right_steer_at_higher_right_yaw': float(np.mean(yaw < 0.)),
    }


def assess(root, episode):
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
    if count != result['steps'] or not count or np.min(data['proprio'][:, 0]) < 2.:
        raise ValueError('Expected executed RISE actions with room for the lower-speed comparison')
    cfg = elements.Config.load(root / 'config.yaml').update({
        'jax.platform': 'cpu', 'jax.prealloc': False, 'jax.compute_dtype': 'float32'})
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
    pure = nj.pure(lambda x: model.pol(x, bdims=1)['action'].pred().astype(jnp.float32))

    @jax.jit
    def compare(weights, projection, cnn, batch):
        x = model.feat2tensor({'deter': batch['dyn/deter'], 'stoch': batch['dyn/stoch']})
        estimate = camera(cnn, batch['image'])

        def predict(speed, yaw):
            alt = batch['proprio'] + jnp.array([speed, yaw], jnp.float32)
            inp = actor_input(x, estimate, alt, projection)
            return pure(weights, inp, seed=0, create=False, modify=False)[1]

        return {'baseline': predict(0., 0.), 'faster': predict(2., 0.), 'slower': predict(-2., 0.),
                'rightward': predict(0., .1), 'leftward': predict(0., -.1)}

    parts = []
    for start in range(0, count, 128):
        indexes = np.minimum(np.arange(start, start + 128), count - 1)
        batch = jax.device_put({k: v[indexes] for k, v in data.items() if k != 'action'})
        parts.append(jax.device_get(compare(weights, proj, cnn, batch)))
    combined = {key: np.concatenate([part[key] for part in parts])[:count] for key in parts[0]}
    error = np.abs(combined['baseline'] - data['action']).max(axis=0)
    # Batched CPU inference and original RTX inference differ numerically.
    # Exact replay on the original GPU is an independent requirement.
    devices = record.get('policy_runtime', {}).get('policy_devices', [])
    from_gpu = len(devices) == 1 and devices[0].get('platform') == 'gpu'
    limit = .01 if from_gpu else .0001
    if not np.isfinite(error).all() or error.max() > limit:
        raise ValueError(f'The batched CPU reconstruction did not reproduce controls, error {error}')
    return {
        'kind': 'offline_actor_motion_input_sensitivity',
        'checkpoint_sha256': digest, 'trajectory_sha256': sha256(data_path),
        'maximum_absolute_error_steer_and_pedal': error.tolist(),
        'batched_cpu_reconstruction_tolerance': limit,
        'gpu_to_cpu_diagnostic': from_gpu,
        'perturbations': {'speed_mps': [-2., 2.], 'right_yaw_rate_rad_s': [-.1, .1]},
        'responses': responses(combined),
        'interpretation': ('Each comparison changes one direct motion input. Image and Dreamer state '
                           'are fixed. These are individual decisions, not alternative laps.'),
    }


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--episode', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    write_json(args.output, assess(args.run, args.episode))

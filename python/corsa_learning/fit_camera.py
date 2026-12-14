"""Learn a road representation for Dreamer from real RISE observations.

Privileged road geometry creates two offline labels. Neither it nor the
controller participates in the learned policy. No action is generated here.
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from corsa_env.game import GameEnv
from .centerline_teacher import CenterlineTeacher, CONTROLLER_PATH
from .common import source_provenance, write_json
from .demonstrations import dataset_episodes, sha256
from .visual_actor import camera_init, road_features
from corsa_env import ROOT


def targets(directory, meta, teacher):
    """Counterfactual road-center demands for the recorded vehicle state."""
    states = Path(directory) / meta['states_file']
    if sha256(states) != meta['states_sha256']:
        raise ValueError('State sidecar changed')
    result = []
    for row in json.loads(states.read_bytes())[:-1]:
        action, info = teacher.control(row['state'], row['info'])
        result.append([*action, -100 * info['curvature_left'], info['target_speed_mps'] - 20.])
    return np.asarray(result, np.float32)


def fit(images, labels, steps, seed):
    rng = np.random.default_rng(seed)
    params = camera_init(seed)
    schedule = optax.warmup_cosine_decay_schedule(1e-4, .001, min(80, steps // 4), steps, 1e-4)
    optimizer = optax.chain(optax.clip_by_global_norm(5.), optax.adamw(schedule))
    state = optimizer.init(params)
    braking = np.flatnonzero(labels[:, 1] < -.3)
    if not len(braking):
        raise ValueError('Expected at least one slower corner in the RISE demonstrations')

    def loss(params, batch, target):
        error = road_features(params, batch) - target
        objective = (jnp.sqrt(.01 + jnp.square(error)) * jnp.array([1., .75])).mean()
        return objective, jnp.abs(error).mean(axis=0)

    @jax.jit
    def update(params, state, batch, target):
        (_, error), gradient = jax.value_and_grad(loss, has_aux=True)(params, batch, target)
        changes, state = optimizer.update(gradient, state, params)
        return optax.apply_updates(params, changes), state, error

    metrics = []
    for step in range(1, steps + 1):
        idx = np.concatenate([rng.integers(len(images), size=52), rng.choice(braking, 12)])
        batch, target = images[idx], labels[idx]
        flip = rng.random(len(batch)) < .5
        batch[flip] = batch[flip, :, ::-1, :]
        target[flip, 0] *= -1
        params, state, error = update(params, state, batch, target)
        if step in (1, steps) or step % 500 == 0:
            if not np.isfinite(error).all():
                raise FloatingPointError('Non-finite camera loss')
            metrics.append({'update': step, 'training_batch_mae': np.asarray(error).tolist()})
            print(json.dumps(metrics[-1]), flush=True)
    return jax.device_get(params), metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', action='append', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--updates', type=int, default=4000)
    parser.add_argument('--seed', type=int, default=367)
    args = parser.parse_args(argv)
    if args.updates < 4:
        parser.error('Need at least four updates for warmup and decay')
    args.output.mkdir(parents=True, exist_ok=False)
    teacher = CenterlineTeacher()
    images, labels, imports = [], [], []
    for directory in args.dataset:
        manifest = Path(directory) / 'dataset.json'
        digest = sha256(manifest)
        if digest in imports:
            raise ValueError('Duplicate camera dataset')
        imports.append(digest)
        for meta, data in dataset_episodes(directory, GameEnv().obs_space):
            if meta['track_split'] != 'train' or meta['track_id'] != 'rwanda_official_short':
                raise ValueError('RISE training data only')
            values = targets(directory, meta, teacher)
            images.append(data['image'][:-1, 12:36].copy())
            labels.append(values[:, 2:])
        if digest != sha256(manifest):
            raise ValueError('Dataset changed while fitting')
    weights, history = fit(np.concatenate(images), np.concatenate(labels), args.updates, args.seed)
    output = args.output / 'camera.npz'
    np.savez(output, **weights)
    write_json(args.output / 'camera.json', {
        'source': source_provenance(), 'dataset_manifest_sha256': imports,
        'training_track': 'rwanda_official_short', 'images': sum(map(len, images)),
        'controller_sha256': sha256(ROOT / CONTROLLER_PATH), 'teacher_settings': teacher.profile(),
        'targets': ['rightward pursuit curvature times 100', 'desired speed in m/s minus 20'],
        'camera_input': 'rows 12:36 of the same 64x64 RGB actor input',
        'inference_inputs': ['image'], 'actor_controls_supplied': False,
        'training_samples': '52 uniform + 12 lower target speed examples per update, 50% mirror',
        'camera_updates': args.updates, 'seed': args.seed, 'camera_sha256': sha256(output),
        'metrics': history})


if __name__ == '__main__':
    main()

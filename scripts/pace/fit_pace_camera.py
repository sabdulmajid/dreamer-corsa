"""Learn target speed and steering curvature from RISE training images.

Only offline labels see geometry or poses. No camera parameters encode a
speed command directly. The deployed estimator uses the existing actor crop.
"""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from corsa_env.game import GameEnv
from corsa_learning.centerline_teacher import CenterlineTeacher, TRACK_HASH
from corsa_learning.common import source_provenance, write_json
from corsa_learning.demonstrations import dataset_episodes, sha256
from corsa_learning.visual_actor import camera_init, road_features


@dataclass(frozen=True)
class Pace:
    max_speed_mps: float = 35.
    lateral_accel_mps2: float = 10.5
    brake_mps2: float = 5.
    acceleration_mps2: float = 7.
    reserve_m: float = 16.
    lookahead_s: float = .4

    def __post_init__(self):
        values = np.asarray(list(asdict(self).values()))
        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError('Pace settings must be positive and finite')
        if not 22 < self.max_speed_mps <= 85:
            raise ValueError('Expected maximum speed in m/s')


def profile(road, cfg):
    """One-metre samples with a periodic braking and acceleration envelope."""
    if not road.length.is_integer():
        raise ValueError('The pinned TRAIN circuit must have a whole-meter length')
    s = np.arange(road.length)
    headings = np.unwrap(np.arctan2(road.tangents[:, 0], road.tangents[:, 2]))
    heading = np.interp(s, road.distance, headings)
    change = np.roll(heading, -4) - np.roll(heading, 4)
    curvature = np.abs(np.arctan2(np.sin(change), np.cos(change))) / 8
    # The radius limits corner speed. A time margin is included implicitly
    # by advancing braking points by reserve_m and holding speeds past apex.
    v2 = np.clip(cfg.lateral_accel_mps2 / np.maximum(curvature, .00001),
                 13. ** 2, cfg.max_speed_mps ** 2)
    max_braking = int(np.ceil(cfg.max_speed_mps ** 2 / (2 * cfg.brake_mps2) + cfg.reserve_m))
    slow = v2.copy()
    for d in range(1, min(max_braking + 1, len(s))):
        slow = np.minimum(slow, np.roll(v2, -d) + 2 * cfg.brake_mps2 * max(0., d - cfg.reserve_m))
    speed = slow.copy()
    max_accel = int(np.ceil(cfg.max_speed_mps ** 2 / (2 * cfg.acceleration_mps2)))
    for d in range(1, min(max_accel + 1, len(s))):
        speed = np.minimum(speed, np.roll(slow, d) + 2 * cfg.acceleration_mps2 * d)
    return np.sqrt(speed)


def labels(directory, meta, road, cfg, speeds):
    """Pursuit curvature is right-positive, as in the actor's visual features."""
    states = Path(directory) / meta['states_file']
    if sha256(states) != meta['states_sha256']:
        raise ValueError('TRAIN state sidecar changed')
    rows = json.loads(states.read_bytes())[:-1]
    if (not rows or any(row['info']['track_id'] != 'rwanda_official_short'
            or row['info']['mode'] != 'native_reference'
            or row['info']['track_split'] != 'train' for row in rows)):
        raise ValueError('Expected original RISE training references only')
    s = np.array([row['info']['track_s_m'] for row in rows])
    position = np.array([row['state']['position'] for row in rows])
    x, y, z, w = np.array([row['state']['quaternion'] for row in rows]).T
    left = np.stack([1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)], axis=-1)
    forward = np.stack([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)], axis=-1)
    target = np.interp(s, np.arange(len(speeds)), speeds, period=road.length)
    ahead = s + 3. + cfg.lookahead_s * target
    destination = np.stack([np.interp(ahead, road.distance, coord, period=road.length)
                            for coord in road.positions.T], axis=-1)
    dx = ((destination - position) * left).sum(-1)
    dz = ((destination - position) * forward).sum(-1)
    curvature = -2 * dx / np.maximum(1., dx * dx + dz * dz)
    return np.stack([100 * curvature, target - 20.], axis=-1).astype(np.float32)


def train(images, target, cfg, updates, seed):
    # Scale both channels to similar ranges. Fold the inverse into the last
    # linear map for compatibility with the original camera feature interface.
    rng = np.random.default_rng(seed)
    scale = np.array([1., .15], np.float32)
    slow = np.flatnonzero(target[:, 1] + 20 < .8 * cfg.max_speed_mps)
    tight = np.flatnonzero(target[:, 1] + 20 < 22)
    if min(len(slow), len(tight)) == 0:
        raise ValueError('Training data must contain slow corners')
    params = camera_init(seed)
    schedule = optax.warmup_cosine_decay_schedule(1e-4, .001, min(80, updates // 4), updates, 5e-5)
    optimizer = optax.chain(optax.clip_by_global_norm(5.), optax.adamw(schedule))
    state = optimizer.init(params)

    def loss(params, images, truth):
        error = road_features(params, images) - truth
        smooth = jnp.sqrt(.005 + jnp.square(error))
        # Penalise excessive approach speed more than an early lift.
        cost = smooth[:, 0] + .72 * smooth[:, 1] + .15 * error[:, 1]
        return cost.mean(), jnp.abs(error / scale).mean(0)

    @jax.jit
    def update(params, state, images, truth):
        (_, metrics), grads = jax.value_and_grad(loss, has_aux=True)(params, images, truth)
        changes, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, changes), state, metrics

    history = []
    for step in range(1, updates + 1):
        idx = np.concatenate([rng.integers(len(images), size=44),
                              rng.choice(slow, 12), rng.choice(tight, 8)])
        batch, truth = images[idx], target[idx] * scale
        flip = rng.random(len(idx)) < .5
        batch[flip] = batch[flip, :, ::-1]
        truth[flip, 0] *= -1
        params, state, metrics = update(params, state, batch, truth)
        if step in (1, updates) or step % 500 == 0:
            history.append(dict(update=step, batch_mae=np.asarray(metrics).tolist()))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
    params = jax.device_get(params)
    params['w2'] = params['w2'] / scale
    return params, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=6000)
    parser.add_argument('--seed', type=int, default=367)
    for key, value in asdict(Pace()).items():
        parser.add_argument('--' + key.replace('_', '-'), default=value, type=float)
    args = parser.parse_args()
    if args.updates < 4:
        parser.error('At least four updates are required')
    cfg = Pace(**{k: getattr(args, k) for k in asdict(Pace())})
    args.output.mkdir(parents=True, exist_ok=False)
    road = CenterlineTeacher()
    speeds = profile(road, cfg)
    images, target, imports = [], [], []
    for directory in args.dataset:
        manifest = directory / 'dataset.json'
        digest = sha256(manifest)
        if digest in imports:
            raise ValueError('Duplicate camera dataset')
        imports.append(digest)
        for meta, data in dataset_episodes(directory, GameEnv().obs_space):
            target.append(labels(directory, meta, road, cfg, speeds))
            images.append(data['image'][:-1, 12:36].copy())
            print('Validated', len(images), 'episodes', len(images[-1]), 'labels', flush=True)
        if digest != sha256(manifest):
            raise ValueError('Camera dataset changed')
    weights, history = train(np.concatenate(images), np.concatenate(target), cfg, args.updates, args.seed)
    path = args.output / 'camera.npz'
    np.savez(path, **weights)
    write_json(args.output / 'camera.json', {
        'source': source_provenance(), 'training_script_sha256': sha256(__file__),
        'training_track': 'rwanda_official_short', 'track_sha256': TRACK_HASH,
        'dataset_manifest_sha256': imports, 'images': sum(map(len, images)),
        'targets': ['100 times rightward pursuit curvature', 'target speed in m/s minus 20'],
        'profile': asdict(cfg), 'camera_input': 'rows 12:36 of original actor image',
        'actor_controls_supplied': False, 'inference_inputs': ['image'],
        'sampling': '44 uniform, 12 under 80% speed ceiling, 8 below 22 m/s, 50% horizontal flips',
        'camera_updates': args.updates, 'seed': args.seed, 'camera_sha256': sha256(path),
        'metrics': history})


if __name__ == '__main__':
    main()

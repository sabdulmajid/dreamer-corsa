"""Teach the original Dreamer mean actor to regulate speed and anticipate turns.

Use the original RISE observations and active controls for recurrent inference.
During actor fitting only, vary the speed and yaw features to teach recovery
above and below the target. These examples do not train simulator dynamics.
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
import optax
import portal

from corsa_learning.behavior_clone import parameter_digest
from corsa_learning.centerline_teacher import TRACK_HASH
from corsa_learning.common import agent_for, environment, source_provenance, write_json
from corsa_learning.demonstrations import sha256
from corsa_learning.evaluate import checkpoint_digest
from corsa_learning.fit_visual_actor import extract
from corsa_learning.sequence_data import load_episodes
from corsa_learning.visual_actor import VARIANT, actor_input, validate_adapter


def control_labels(vision, motion, ceiling, bend_accel=15., throttle_gain=.2):
    """Offline training targets only. The evaluator never runs this function."""
    speed, yaw = motion.T
    demand = vision[:, 0] / 100
    # Dampen over-rotation. wheelbase, steering angle and understeer
    # gradient are from the original centerline teacher.
    angle = (np.arctan(3.4 * demand) + .001 * speed ** 2 * demand
             + 1.7 * (demand - yaw / np.maximum(speed, 10.)))
    steer = angle / np.deg2rad(270 / 14)
    # An apparent very sharp turn also limits the target if braking was late.
    bend_limit = np.sqrt(bend_accel / np.maximum(.0001, np.abs(demand)))
    target = np.clip(np.minimum(vision[:, 1] + 20., bend_limit), 13., ceiling)
    pedal = np.maximum(.08, .12 + .003 * (speed - 20.)) + throttle_gain * (target - speed)
    return np.clip(np.stack([steer, pedal], axis=-1), -1., 1.).astype(np.float32)


def examples(features, rng, idx, ceiling, bend_accel=15., throttle_gain=.2):
    """A full minibatch combines observed and alternative motion features."""
    latent, camera, proprio = features
    motion = proprio[idx].copy()
    vision = camera[idx]
    # Keep one quarter unchanged. Half of the rest are near the setpoint,
    # the other half include late braking, fresh acceleration and recovery.
    count = 3 * len(idx) // 4
    demand = vision[:count, 0] / 100
    base = np.clip(vision[:count, 1] + 20, 13, ceiling)
    scale = np.where(rng.random(count) < .5, 1., 4.)
    speed = np.clip(base + scale * rng.normal(size=count), 5., ceiling + 5.)
    yaw = np.clip(speed * demand * rng.random(count) + .15 * rng.normal(size=count), -1.5, 1.5)
    motion[:count] = np.stack([speed, yaw], axis=-1)
    target = control_labels(vision, motion, ceiling, bend_accel, throttle_gain)
    return latent[idx], vision, motion, target


def fit(agent, features, ceiling, updates, seed):
    model = agent.model
    rng = np.random.default_rng(seed)
    params = {k: v for k, v in agent.params.items() if k.startswith('pol/')}
    proj = rng.normal(size=(6, features[0].shape[1])).astype(np.float32)
    params = (params, jax.device_put(proj))
    optimizer = optax.chain(optax.clip_by_global_norm(1.),
        optax.adam(optax.warmup_cosine_decay_schedule(1e-4, 7e-4,
            min(100, updates // 4), updates, 2e-5)))
    state = jax.jit(optimizer.init)(params)
    actor = nj.pure(lambda x: model.pol(x, bdims=1)['action'].pred().astype(jnp.float32))

    def loss(params, latent, vision, motion, target):
        x = actor_input(latent, vision, motion, params[1])
        estimate = actor(params[0], x, seed=0, create=False, modify=False)[1]
        error = estimate - target
        loss = (jnp.sqrt(error ** 2 + .000025) * jnp.array([2.5, 1.])).mean()
        return loss, jnp.abs(error).mean(axis=0)

    @jax.jit
    def update(params, state, *batch):
        (_, metrics), gradient = jax.value_and_grad(loss, has_aux=True)(params, *batch)
        changes, state = optimizer.update(gradient, state, params)
        return optax.apply_updates(params, changes), state, metrics

    vision = features[1]
    corners = np.flatnonzero((np.abs(vision[:, 0]) > 1.5) | (vision[:, 1] < 3.))
    if not len(corners):
        raise ValueError('Missing RISE turns')
    history = []
    for i in range(1, updates + 1):
        idx = np.concatenate([rng.integers(len(vision), size=160), rng.choice(corners, 96)])
        rng.shuffle(idx)
        batch = examples(features, rng, idx, ceiling)
        params, state, error = update(params, state, *jax.device_put(batch))
        if i in (1, updates) or i % 500 == 0:
            history.append({'step': i, 'training_batch_mae': jax.device_get(error).tolist()})
            print(json.dumps(history[-1], allow_nan=False), flush=True)
    actor, projection = jax.device_get(params)
    if not all(np.isfinite(v).all() for v in actor.values()):
        raise FloatingPointError('Non-finite actor')
    return actor, projection, history


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run', type=Path, required=True)
    p.add_argument('--dataset', type=Path, action='append', required=True)
    p.add_argument('--camera', type=Path, required=True)
    p.add_argument('--logdir', type=Path, required=True)
    p.add_argument('--platform', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--seed', type=int, default=367)
    p.add_argument('--updates', type=int, default=6000)
    p.add_argument('--speed-limit-mps', type=float)
    args = p.parse_args(argv)
    if args.updates < 4:
        p.error('At least four updates required')
    root, out = args.source_run.resolve(), args.logdir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    run = json.loads((root / 'run.json').read_bytes())
    source = source_provenance()
    if source['simulator_commit'] != run['source']['simulator_commit'] or run.get('visual_actor_variant'):
        raise ValueError('Start with the pinned native Dreamer model')
    env = environment(SimpleNamespace(**run))
    episodes, imports = load_episodes(run, args.dataset, env.obs_space, 100000)
    settings = json.loads((args.camera / 'camera.json').read_bytes())
    if (not settings.get('dataset_manifest_sha256')
            or sha256(args.camera / 'camera.npz') != settings['camera_sha256']
            or not set(settings['dataset_manifest_sha256']).issubset(
                entry['dataset_manifest_sha256'] for entry in imports)
            or settings['training_track'] != 'rwanda_official_short'
            or settings.get('track_sha256') != TRACK_HASH
            or settings['source']['simulator_commit'] != source['simulator_commit']):
        raise ValueError('Unverified camera weights or training split')
    maximum = settings['profile']['max_speed_mps']
    ceiling = args.speed_limit_mps if args.speed_limit_mps is not None else maximum
    if not 22 < ceiling <= maximum <= 85:
        raise ValueError('The actor speed limit must be within the camera training profile')
    with np.load(args.camera / 'camera.npz', allow_pickle=False) as archive:
        weights = dict(archive)
    print('Verified RISE TRAIN datasets and camera', flush=True)
    cfg = elements.Config.load(root / 'config.yaml').update({
        'logdir': str(out), 'jax.platform': args.platform, 'jax.prealloc': False})
    if args.platform == 'cpu':
        cfg = cfg.update({'jax.compute_dtype': 'float32'})
    cfg.save(out / 'config.yaml')
    portal.setup(ipv6=False)
    agent = agent_for(cfg, env)
    env.close()
    path = root / 'ckpt' / (root / 'ckpt/latest').read_text().strip()
    digest = checkpoint_digest(path)
    if not (path / 'done').is_file() or len(list(path.glob('agent*.pkl'))) != 1:
        raise ValueError('Expected a complete single agent checkpoint')
    with (path / 'agent.pkl').open('rb') as stream:
        saved = pickle.load(stream)
    frozen_digest = parameter_digest(saved['params'])
    native_counters = dict(saved['counters'])
    agent.load(saved)
    features = extract(agent, episodes, weights, args.seed)
    print('Extracted posterior, camera and motion', [a.shape for a in features], flush=True)
    actor, projection, metrics = fit(agent, features, ceiling, args.updates, args.seed)
    adapter = {'variant': VARIANT, 'camera': weights, 'projection': projection}
    validate_adapter(adapter, features[0].shape[1])
    saved['params'].update(actor)
    saved['visual_adapter'] = adapter
    checkpoint = out / 'ckpt' / (path.name + '-pace')
    checkpoint.mkdir(parents=True)
    with (checkpoint / 'agent.pkl').open('wb') as stream:
        pickle.dump(saved, stream, protocol=4)
    with (checkpoint / 'agent.pkl').open('rb') as stream:
        verified = pickle.load(stream)
    if (parameter_digest(verified['params']) != frozen_digest
            or verified['counters'] != native_counters):
        raise RuntimeError('Actor fitting changed the frozen model or its counters')
    (checkpoint / 'done').write_bytes((path / 'done').read_bytes())
    (out / 'ckpt/latest').write_text(checkpoint.name)
    if checkpoint_digest(path) != digest:
        raise RuntimeError('Source checkpoint changed')
    history = list(run['training_source_segments'])
    history.extend({'stage_type': 'visual_actor_dataset_import', 'source': source, 'import': entry}
                   for entry in imports)
    history.append({'stage_type': VARIANT, 'source': source, 'source_checkpoint_sha256': digest,
        'camera': settings, 'seed': args.seed, 'actor_updates': args.updates,
        'training_script_sha256': sha256(__file__), 'speed_limit_mps': ceiling,
        'trained': ['pol/* mean path', 'continuous camera projection'],
        'frozen': 'Native encoder, RSSM, decoder, critic, optimizer state and counters',
        'labels': 'Offline speed feedback and steering imitation on camera estimates. '
                  'Three quarters of examples vary speed and yaw in actor inputs only.',
        'action_history': 'Only executed actions drive the frozen recurrent state',
        'objective': 'Smooth absolute error of native actor means, 2.5 times weight on steering',
        'sampling': '160 uniform plus 96 turn or slow examples per update',
        'transitions': len(features[0]), 'new_online_environment_observations': 0})
    run.update(source=source, training_source_segments=history, logdir='.', platform=args.platform,
        behavior_cloning_assisted=True, demonstration_assisted=True, visual_actor_variant=VARIANT,
        evidence_kind='dreamer_with_learned_camera_skip',
        demonstration_policy_source='offline_rise_pace_imitation',
        behavior_cloning_updates=run.get('behavior_cloning_updates', 0) + args.updates,
        camera_training_updates=settings['camera_updates'], evaluation_only=True)
    write_json(out / 'run.json', run)
    write_json(out / 'summary.json', {'status': 'complete', 'updates': int(agent.n_updates),
        'checkpoint_sha256': checkpoint_digest(checkpoint), 'metrics': metrics,
        'source_checkpoint_sha256': digest, 'visual_actor_variant': VARIANT,
        'camera_training_updates': settings['camera_updates'], 'visual_actor_updates': args.updates,
        'non_actor_parameters_sha256': frozen_digest, 'unchanged_native_counters': native_counters,
        'training_examples': len(features[0]), 'driving_success_claim': False})


if __name__ == '__main__':
    main()

"""Fit Dreamer's mean actor with learned camera skip features on validated RISE data.

This exports an evaluation checkpoint only. The native world model stays frozen.
The auxiliary camera never produces driving commands. All executed controls
come from the fine-tuned upstream model.pol Gaussian mean.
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

from .centerline_teacher import CenterlineTeacher
from .behavior_clone import parameter_digest
from .common import agent_for, environment, source_provenance, write_json
from .demonstrations import sha256
from .evaluate import checkpoint_digest
from .fit_camera import targets
from .sequence_data import load_episodes
from .visual_actor import VARIANT, actor_input, camera, validate_adapter


def extract(agent, episodes, weights, seed, chunk=128):
    """Compute full recurrent histories with the actual preceding action."""
    model = agent.model

    def observe(carry, obs, previous):
        reset = obs['is_first']
        _, _, tokens = model.enc({}, obs, reset, training=False)
        carry, _, features = model.dyn.observe(carry, tokens, {'action': previous}, reset, training=False)
        return carry, model.feat2tensor(features)[0].astype(jnp.float32)

    pure = nj.pure(observe)
    params = {k: v for k, v in agent.params.items() if k.startswith(('enc/', 'dyn/'))}

    @jax.jit
    def step(params, carry, obs, previous, rng):
        # Ninjax scan needs access tracking. Its returned parameter tree is
        # discarded, so this extraction cannot alter the frozen checkpoint.
        _, result, _, modified, created = pure(params, carry, obs, previous,
            seed=rng, create=False, modify=True, track=True)
        if modified or created:
            raise RuntimeError('Feature extraction must keep the world model fixed')
        return result

    view = jax.jit(camera)
    initial = jax.jit(lambda: nj.pure(lambda: model.dyn.initial(1))({}, seed=0)[1])()
    weights = jax.device_put(weights)
    outputs = []
    rng = np.random.default_rng(seed)
    for episode in episodes:
        data = episode.data
        carry = initial
        for start in range(0, len(data['image']) - 1, chunk):
            count = min(chunk, len(data['image']) - 1 - start)
            idx = np.minimum(start + np.arange(chunk), start + count - 1)
            batch = {k: data[k][idx][None] for k in ('image', 'proprio', 'is_first')}
            previous = data['action'][idx - 1][None]  # final unused action is zero at reset
            key = rng.integers(2**32, size=2, dtype=np.uint32)
            obs, prior, key = jax.device_put((batch, previous, key))
            carry, latent = step(params, carry, obs, prior, key)
            estimated = view(weights, jax.device_put(batch['image'][0]))
            latent, estimated = jax.device_get((latent, estimated))
            outputs.append([np.asarray(latent)[:count], np.asarray(estimated)[:count],
                            batch['proprio'][0, :count]])
    return tuple(np.concatenate(items) for items in zip(*outputs))


def optimize(agent, inputs, target, updates, seed):
    """Backpropagate through the upstream Gaussian mean and the projection."""
    model = agent.model
    rng = np.random.default_rng(seed)
    actor = {k: v for k, v in agent.params.items() if k.startswith('pol/')}
    proj = rng.normal(size=(6, inputs[0].shape[1])).astype(np.float32)
    params = (actor, jax.device_put(proj))
    optimizer = optax.chain(optax.clip_by_global_norm(1.),
        optax.adam(optax.warmup_cosine_decay_schedule(1e-4, 7e-4, min(100, updates // 4), updates, 3e-5)))
    state = jax.jit(optimizer.init)(params)

    def mean(x):
        return model.pol(x, bdims=1)['action'].pred().astype(jnp.float32)

    pure = nj.pure(mean)

    def objective(params, latent, vision, motion, action):
        features = actor_input(latent, vision, motion, params[1])
        pred = pure(params[0], features, seed=0, create=False, modify=False)[1]
        error = pred - action
        loss = (jnp.sqrt(error ** 2 + .000025) * jnp.array([2., 1.])).mean()
        return loss, jnp.abs(error).mean(axis=0)

    @jax.jit
    def update(params, state, *batch):
        (_, metrics), gradient = jax.value_and_grad(objective, has_aux=True)(params, *batch)
        changes, state = optimizer.update(gradient, state, params)
        return optax.apply_updates(params, changes), state, metrics

    corners = np.flatnonzero((np.abs(target[:, 0]) > .26) | (target[:, 1] < -.1))
    if not len(corners):
        raise ValueError('Missing RISE turns')
    metrics = []
    for i in range(1, updates + 1):
        idx = np.concatenate([rng.integers(len(target), size=192), rng.choice(corners, 64)])
        batch = [array[idx] for array in (*inputs, target)]
        params, state, error = update(params, state, *jax.device_put(batch))
        if i in (1, updates) or i % 500 == 0:
            metrics.append({'step': i, 'training_batch_mae': jax.device_get(error).tolist()})
            print(json.dumps(metrics[-1], allow_nan=False), flush=True)
    actor, projection = jax.device_get(params)
    if not all(np.isfinite(v).all() for v in actor.values()):
        raise FloatingPointError('Non-finite actor')
    return actor, projection, metrics


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run', type=Path, required=True)
    p.add_argument('--dataset', type=Path, action='append', required=True)
    p.add_argument('--camera', type=Path, required=True)
    p.add_argument('--logdir', type=Path, required=True)
    p.add_argument('--platform', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--seed', type=int, default=367)
    p.add_argument('--updates', type=int, default=4000)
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
    if (not settings['dataset_manifest_sha256']
            or sha256(args.camera / 'camera.npz') != settings['camera_sha256']
            or not set(settings['dataset_manifest_sha256']).issubset(
                entry['dataset_manifest_sha256'] for entry in imports)
            or settings['training_track'] != 'rwanda_official_short'
            or settings['source']['simulator_commit'] != source['simulator_commit']):
        raise ValueError('Unverified camera weights or training split')
    with np.load(args.camera / 'camera.npz', allow_pickle=False) as archive:
        weights = dict(archive)
    print('Verified TRAIN datasets and camera', flush=True)
    teacher = CenterlineTeacher()
    target = np.concatenate([targets(args.dataset[ep.dataset_index],
        imports[ep.dataset_index]['episodes'][ep.episode_index], teacher)[:, :2] for ep in episodes])
    cfg = elements.Config.load(root / 'config.yaml').update({
        'logdir': str(out.resolve()), 'jax.platform': args.platform, 'jax.prealloc': False})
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
    actor, projection, metrics = optimize(agent, features, target, args.updates, args.seed)
    adapter = {'variant': VARIANT, 'camera': weights, 'projection': projection}
    validate_adapter(adapter, features[0].shape[1])
    saved['params'].update(actor)
    saved['visual_adapter'] = adapter
    checkpoint = out / 'ckpt' / (path.name + '-visual')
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
        'trained': ['pol/* mean path', 'continuous camera projection'],
        'frozen': 'Native encoder, RSSM, decoder, critic, optimizer state and counters',
        'labels': 'Offline centerline relabelling at every nonterminal TRAIN observation, including forced rows',
        'action_history': 'Only executed actions drive the frozen recurrent state',
        'objective': 'Smooth absolute error of native actor means, double weight on steering',
        'sampling': '192 uniform plus 64 tight-turn or braking examples per update',
        'transitions': len(target), 'new_online_environment_observations': 0})
    run.update(source=source, training_source_segments=history, logdir='.', platform=args.platform,
        behavior_cloning_assisted=True, demonstration_assisted=True, visual_actor_variant=VARIANT,
        evidence_kind='dreamer_with_learned_camera_skip', demonstration_policy_source=teacher.policy_source,
        behavior_cloning_updates=run.get('behavior_cloning_updates', 0) + args.updates,
        camera_training_updates=settings['camera_updates'], evaluation_only=True)
    write_json(out / 'run.json', run)
    write_json(out / 'summary.json', {'status': 'complete', 'updates': int(agent.n_updates),
        'checkpoint_sha256': checkpoint_digest(checkpoint), 'metrics': metrics,
        'source_checkpoint_sha256': digest, 'visual_actor_variant': VARIANT,
        'camera_training_updates': settings['camera_updates'], 'visual_actor_updates': args.updates,
        'non_actor_parameters_sha256': frozen_digest, 'unchanged_native_counters': native_counters,
        'training_examples': len(target), 'driving_success_claim': False})


if __name__ == '__main__':
    main()

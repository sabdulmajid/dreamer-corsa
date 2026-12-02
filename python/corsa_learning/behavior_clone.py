"""Actor-only imitation on frozen Dreamer features, separate from native RL.

The native Gaussian actor fits executed TRAIN-reference controls by negative
log likelihood. No world-model, critic, or native optimizer parameter changes.
"""
import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path
from types import SimpleNamespace

import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import optax
import portal

from corsa_env.reset import EnvResetState, recover_legacy_next_reset
from .common import (agent_for, environment, replay_for, source_provenance,
                     write_json, validate_training_dataset)
from .demonstrations import dataset_episodes, executed_action_carry, sha256
from .evaluate import checkpoint_digest
from .offline import copy_run

FEATURE_COUNTER_BASE = 3_000_000_000_000


def parameter_digest(params, actor=False):
    """Hash values, names, shapes, and dtypes, including native optimizer state."""
    digest = hashlib.sha256()
    selected = {k: v for k, v in params.items() if k.startswith('pol/') == actor}
    if not selected:
        raise ValueError('Empty parameter selection')
    for name, value in sorted(jax.device_get(selected).items()):
        value = np.asarray(value)
        digest.update(json.dumps([name, str(value.dtype), value.shape]).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def frozen_features(agent, directory, max_steps):
    """Replay full histories once; target a[t] follows posterior observation t."""
    counter_before = int(agent.n_actions)
    features, actions, episode_ids, observation_ids, imported = [], [], [], [], []
    steps, excluded_count, observed = 0, 0, 0
    try:
        for episode_index, (metadata, data) in enumerate(dataset_episodes(directory, agent.obs_space)):
            count = len(data['image']) - 1
            if steps + count > max_steps:
                break
            excluded = set(metadata.get('bc_excluded_action_indices', []))
            with agent.n_actions.lock:
                agent.n_actions.value = FEATURE_COUNTER_BASE + episode_index * 1_000_000
            carry = agent.init_policy(1)
            for index in range(len(data['image'])):
                obs = {key: data[key][index][None] for key in agent.obs_space}
                carry, _, _ = agent.policy(carry, obs, mode='eval')
                observed += 1
                # The native wrapper returns a tree of per-batch lists. Read
                # the current posterior before replacing its sampled action.
                posterior = jax.device_get(carry[1])
                # Forced perturbation controls remain in the recurrent history
                # below, but are never targets for the learned actor.
                if not data['is_last'][index] and index not in excluded:
                    feature = np.concatenate([np.asarray(posterior['deter'][0]).reshape(-1),
                                              np.asarray(posterior['stoch'][0]).reshape(-1)])
                    features.append(feature.astype(np.float32))
                    actions.append(data['action'][index])
                    episode_ids.append(episode_index)
                    observation_ids.append(index)
                carry = executed_action_carry(carry, data['action'][index][None])
            steps += count
            excluded_count += len(excluded)
            imported.append({**{key: metadata[key] for key in (
                'file', 'sha256', 'track_id', 'track_split', 'steps', 'valid_reference_lap')},
                'bc_excluded_action_indices': sorted(excluded),
                'bc_excluded_action_count': len(excluded),
                'collection_episode_index': metadata.get('collection_episode_index', episode_index)})
    finally:
        with agent.n_actions.lock:
            agent.n_actions.value = counter_before
    if not features:
        raise ValueError('No whole demonstration episode fits the feature limit')
    arrays = {'features': np.stack(features), 'action': np.stack(actions),
              'episode_index': np.asarray(episode_ids, np.int32),
              'observation_index': np.asarray(observation_ids, np.int32)}
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError('Non-finite frozen feature data')
    manifest = json.loads((Path(directory) / 'dataset.json').read_text())
    provenance = {key: manifest[key] for key in ('policy_source', 'profile',
        'controller_source_path', 'controller_sha256', 'controller_helper_sha256', 'provenance', 'tracks')}
    provenance.update({key: manifest.get(key) for key in (
        'collection', 'collector_source_path', 'collector_sha256')})
    provenance.update(dataset_manifest_sha256=sha256(Path(directory) / 'dataset.json'),
        episodes=imported, action_transitions=steps, supervised_rows=len(features),
        observed_observations=observed,
        excluded_forced_action_rows=excluded_count,
        terminal_rows_excluded=True, preceding_executed_actions_used=True,
        feature_policy_seed=agent.config.seed, feature_counter_base=FEATURE_COUNTER_BASE,
        native_policy_counter_preserved=True, privileged_state_in_model_inputs=False)
    return arrays, provenance


def actor_functions(model, learning_rate):
    """Use the pinned actor distribution; keep the BC optimizer outside Dreamer."""
    def objective(features, targets):
        distribution = model.pol(jax.lax.stop_gradient(features), bdims=1)['action']
        loss = distribution.loss(targets).mean()
        return loss, {'nll': loss, 'mean_action_mae': jnp.abs(distribution.pred() - targets).mean(),
                      'mean_stddev': distribution.output.stddev.mean()}
    pure = nj.pure(objective)
    def loss(params, features, targets, seed):
        return pure(params, features, targets, seed=seed, create=False, modify=False)[1]
    optimizer = optax.chain(optax.clip_by_global_norm(1.), optax.adam(learning_rate))
    @jax.jit
    def update(params, state, features, targets, seed):
        (_, metrics), gradients = jax.value_and_grad(loss, has_aux=True)(params, features, targets, seed)
        updates, state = optimizer.update(gradients, state, params)
        params = optax.apply_updates(params, updates)
        return params, state, {**metrics, 'gradient_norm': optax.global_norm(gradients)}
    return optimizer, update, jax.jit(loss)


def finite_metrics(metrics):
    result = {key: float(value) for key, value in jax.device_get(metrics).items()}
    if not all(np.isfinite(value) for value in result.values()):
        raise FloatingPointError('Non-finite actor-only update metrics')
    return result


def replay_hashes(directory):
    return {path.name: sha256(path) for path in sorted(Path(directory).glob('*.npz'))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--logdir', required=True)
    parser.add_argument('--platform', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--updates', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--max-demonstration-steps', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=0, help='BC minibatch sampling only')
    args = parser.parse_args(argv)
    if min(args.updates, args.batch_size, args.max_demonstration_steps) < 1 or args.seed < 0:
        parser.error('Updates, batch size, and limit must be positive; seed must be non-negative')
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('Learning rate must be positive and finite')
    source, outdir = Path(args.source_run).resolve(), Path(args.logdir).resolve()
    source_run = json.loads((source / 'run.json').read_text())
    validate_training_dataset(source_run, args.dataset)
    shape_env = environment(SimpleNamespace(**source_run))
    checked = [metadata['steps'] for metadata, _ in dataset_episodes(args.dataset, shape_env.obs_space)]
    if checked[0] > args.max_demonstration_steps:
        parser.error('No whole first episode fits the demonstration limit')
    copy_run(source, outdir)
    config = elements.Config.load(outdir / 'config.yaml').update({
        'logdir': str(outdir), 'jax.platform': args.platform})
    config.save(outdir / 'config.yaml')
    portal.setup(ipv6=False)
    agent = agent_for(config, shape_env)
    shape_env.close()
    replay, step = replay_for(config), elements.Counter()
    envs = [environment(SimpleNamespace(**source_run), i) for i in range(source_run.get('envs', 1))]
    resets = EnvResetState(envs)
    checkpoint = elements.Checkpoint(outdir / 'ckpt', keep=2, step=step)
    checkpoint.agent, checkpoint.replay, checkpoint.step, checkpoint.env_resets = agent, replay, step, resets
    loaded = checkpoint.latest()
    source_checkpoint = source / 'ckpt' / loaded.name
    source_digest = checkpoint_digest(source_checkpoint)
    checkpoint.load(loaded, keys=['agent', 'replay', 'step'])
    # Native load deliberately resets prefetch's counter to n_updates. BC does
    # not use native training/prefetch, so retain the exact saved counters here.
    with (Path(str(loaded)) / 'agent.pkl').open('rb') as stream:
        saved_counters = pickle.load(stream)['counters']
    for name, counter in (('updates', agent.n_updates), ('batches', agent.n_batches), ('actions', agent.n_actions)):
        with counter.lock:
            counter.value = saved_counters[name]
    if (loaded / 'env_resets.pkl').exists():
        checkpoint.load(loaded, keys=['env_resets'])
    else:
        envs[0].episode = recover_legacy_next_reset(outdir / 'metrics.jsonl', int(step), source_run) - 1
    if int(step) and not len(replay):
        raise ValueError('Source replay has no readable sequences')
    reset_before, replay_before = resets.save(), replay_hashes(outdir / 'replay')
    frozen_before, actor_before = parameter_digest(agent.params), parameter_digest(agent.params, True)
    started = time.monotonic()
    cache, imported = frozen_features(agent, args.dataset, args.max_demonstration_steps)
    np.savez_compressed(outdir / 'bc_features.npz', **cache)
    segment = {'stage_type': 'actor_behavior_cloning', 'source': source_provenance(),
        'start_step': int(step), 'end_step': int(step), 'resumed': False,
        'reset_seed_method': 'not_applicable_no_environment_steps', 'reset_state_preserved': reset_before,
        'source_checkpoint_sha256': source_digest, 'import': imported,
        'objective': 'Native Gaussian negative log likelihood of executed TRAIN-reference actions',
        'trainable_parameters': 'pol/* only', 'frozen_features': True,
        'native_optimizer_policy': 'All native optimizer moments retained unchanged; later online RL is a separate reviewed stage',
        'native_counters_preserved': saved_counters, 'new_online_environment_observations': 0,
        'requested_bc_updates': args.updates, 'bc_batch_size': args.batch_size,
        'bc_learning_rate': args.learning_rate, 'bc_seed': args.seed,
        'optimizer': 'Separate Adam with global gradient norm clipping at 1.0',
        'feature_cache_sha256': sha256(outdir / 'bc_features.npz'),
        'frozen_parameters_sha256_before': frozen_before, 'actor_sha256_before': actor_before}
    history = list(source_run.get('training_source_segments', [{'start_step': 0, 'source': source_run.get('source')}]))
    history.append(segment)
    run = {**source_run, 'logdir': str(outdir), 'platform': args.platform,
        'source': segment['source'], 'training_source_segments': history,
        'evidence_kind': 'behavior_cloning_assisted_dreamer', 'behavior_cloning_assisted': True,
        'behavior_cloning_updates': source_run.get('behavior_cloning_updates', 0),
        'demonstration_assisted': True, 'demonstration_policy_source': imported['policy_source']}
    write_json(outdir / 'run.json', run)
    write_json(outdir / 'summary.json', {'status': 'running', 'stage_type': segment['stage_type'],
                                      'driving_success_claim': False})
    params = {key: value for key, value in agent.params.items() if key.startswith('pol/')}
    optimizer, update, loss = actor_functions(agent.model, args.learning_rate)
    opt_state = jax.jit(optimizer.init)(params)
    rng = np.random.default_rng(args.seed)
    from embodied.jax import internal
    features = internal.device_put(cache['features'], agent.train_mirrored)
    targets = internal.device_put(cache['action'], agent.train_mirrored)
    seed = agent._seeds(FEATURE_COUNTER_BASE, agent.train_mirrored)
    report_indices = np.arange(min(len(cache['features']), 2048), dtype=np.int32)
    @jax.jit
    def batch(features, targets, indices):
        return features[indices], targets[indices]
    report_features, report_targets = batch(features, targets,
        internal.device_put(report_indices, agent.train_mirrored))
    _, before = loss(params, report_features, report_targets, seed)
    before = finite_metrics(before)
    with (outdir / 'bc_metrics.jsonl').open('w', buffering=1) as metrics_file:
        for bc_update in range(1, args.updates + 1):
            indices = rng.integers(len(cache['features']), size=args.batch_size, dtype=np.int32)
            f, a = batch(features, targets, internal.device_put(indices, agent.train_mirrored))
            params, opt_state, metrics = update(params, opt_state, f, a, seed)
            metrics = finite_metrics(metrics)
            metrics_file.write(json.dumps({'bc_update': bc_update, 'native_updates': saved_counters['updates'],
                'metrics': metrics, 'wall_seconds': time.monotonic() - started}, allow_nan=False) + '\n')
    _, after = loss(params, report_features, report_targets, seed)
    after = finite_metrics(after)
    for key, value in params.items():
        if not np.isfinite(np.asarray(jax.device_get(value))).all():
            raise FloatingPointError(f'Non-finite actor parameter {key}')
        agent.params[key] = jax.device_put(value, agent.train_params_sharding[key])
    frozen_after = parameter_digest(agent.params)
    if frozen_after != frozen_before or resets.save() != reset_before:
        raise RuntimeError('BC changed frozen parameters or reset counters')
    if agent.save()['counters'] != saved_counters:
        raise RuntimeError('BC changed native counters')
    checkpoint.save()
    if replay_hashes(outdir / 'replay') != replay_before or checkpoint_digest(source_checkpoint) != source_digest:
        raise RuntimeError('BC changed replay or the source checkpoint')
    with (outdir / 'bc_optimizer.pkl').open('wb') as stream:
        pickle.dump({'schema_version': 1, 'bc_updates': args.updates,
                     'state': jax.device_get(opt_state), 'minibatch_rng': rng.bit_generator.state}, stream)
    segment.update(bc_updates=args.updates, wall_seconds=time.monotonic() - started,
        frozen_parameters_sha256_after=frozen_after, actor_sha256_after=parameter_digest(agent.params, True),
        fitting_metrics_before=before, fitting_metrics_after=after,
        fitting_metrics_scope=f'First {len(report_indices)} cached TRAIN observations; not held-out performance')
    run['behavior_cloning_updates'] += args.updates
    write_json(outdir / 'run.json', run)
    summary = {'status': 'complete', **segment, 'steps': int(step), 'updates': saved_counters['updates'],
        'new_updates': 0, 'checkpoint': str(checkpoint.latest()),
        'checkpoint_sha256': checkpoint_digest(checkpoint.latest()), 'driving_success_claim': False}
    write_json(outdir / 'summary.json', summary)
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()

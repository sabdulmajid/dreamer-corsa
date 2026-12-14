"""Opt-in joint Dreamer sequence imitation on validated actual RISE data.

No environment is stepped. No reference state is supplied to the model.
Native RL counts stay fixed; joint updates also count as imitation updates.
"""
import argparse
import json
import pickle
import signal
import time
from pathlib import Path
from types import SimpleNamespace
import elements
import jax
import numpy as np
import portal
from corsa_env.reset import EnvResetState, recover_legacy_next_reset
from .common import agent_for, environment, replay_for, source_provenance, write_json
from .demonstrations import sha256
from .evaluate import checkpoint_digest
from .offline import copy_run
from .sequence_data import load_episodes, SequenceBatches
from .sequence_objective import TRAINABLE_PREFIXES, parameter_digest, sequence_functions


def file_hashes(directory, pattern='**/*'):
    directory = Path(directory)
    return {str(path.relative_to(directory)): sha256(path)
            for path in sorted(directory.glob(pattern)) if path.is_file()}


def finite_metrics(metrics):
    values = {key: float(value) for key, value in jax.device_get(metrics).items()}
    if not all(np.isfinite(value) for value in values.values()):
        raise FloatingPointError('Non-finite joint sequence metrics')
    return values


def source_segments(source_run, provenance, imports, stage):
    history = list(source_run.get('training_source_segments',
                   [{'start_step': 0, 'source': source_run.get('source')}]))
    history.extend({'stage_type': 'joint_sequence_dataset_import', 'source': provenance,
                    'start_step': stage['start_step'], 'end_step': stage['start_step'],
                    'new_online_environment_observations': 0, 'import': imported}
                   for imported in imports)
    return history + [stage]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True)
    parser.add_argument('--dataset', action='append', required=True, help='Repeat for each RISE dataset')
    parser.add_argument('--logdir', required=True)
    parser.add_argument('--platform', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--updates', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--sequence-length', type=int, default=64)
    parser.add_argument('--world-learning-rate', type=float, default=1e-5)
    parser.add_argument('--actor-learning-rate', type=float, default=3e-4)
    parser.add_argument('--mirror-probability', type=float, default=.5)
    parser.add_argument('--brake-row-weight', type=float, default=1., help='Extra weight for negative pedal targets')
    parser.add_argument('--slow-turn-row-weight', type=float, default=1., help='Extra weight when speed <16 m/s and abs(steer)>=0.05')
    parser.add_argument('--max-demonstration-steps', type=int, default=100000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    if (min(args.updates, args.batch_size, args.sequence_length, args.max_demonstration_steps) < 1
            or args.seed < 0 or not 0 <= args.mirror_probability <= 1
            or not all(np.isfinite(x) and x > 0 for x in
                       (args.world_learning_rate, args.actor_learning_rate, args.brake_row_weight, args.slow_turn_row_weight))):
        parser.error('Use positive limits/rates, nonnegative seed and mirror probability in [0,1]')
    source, outdir = Path(args.source_run).resolve(), Path(args.logdir).resolve()
    source_run = json.loads((source / 'run.json').read_text())
    provenance = source_provenance()
    if provenance.get('simulator_commit') != source_run.get('source', {}).get('simulator_commit'):
        raise ValueError('Current app source must match the actual-game checkpoint')
    shape_env = environment(SimpleNamespace(**source_run))
    episodes, imports = load_episodes(source_run, args.dataset, shape_env.obs_space, args.max_demonstration_steps)
    source_before = file_hashes(source)
    copy_run(source, outdir)
    config = elements.Config.load(outdir / 'config.yaml').update({
        'logdir': str(outdir), 'jax.platform': args.platform})
    if args.platform == 'cpu':
        config = config.update({'jax.compute_dtype': 'float32'})
    config.save(outdir / 'config.yaml')
    portal.setup(ipv6=False)
    agent = agent_for(config, shape_env)
    shape_env.close()
    replay, step = replay_for(config), elements.Counter()
    # These adapters hold reset counters only; none connects to a browser.
    envs = [environment(SimpleNamespace(**source_run), i) for i in range(source_run.get('envs', 1))]
    resets = EnvResetState(envs)
    checkpoint = elements.Checkpoint(outdir / 'ckpt', keep=2, step=step)
    checkpoint.agent, checkpoint.replay, checkpoint.step, checkpoint.env_resets = agent, replay, step, resets
    loaded = checkpoint.latest()
    source_digest = checkpoint_digest(source / 'ckpt' / loaded.name)
    checkpoint.load(loaded, keys=['agent', 'replay', 'step'])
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
        raise ValueError('Copied source replay has no readable sequences')
    reset_before = resets.save()
    replay_before = file_hashes(outdir / 'replay', '*.npz')
    frozen_before = parameter_digest(agent.params, TRAINABLE_PREFIXES, exclude=True)
    groups_before = {prefix: parameter_digest(agent.params, (prefix,)) for prefix in TRAINABLE_PREFIXES}
    params = {key: value for key, value in agent.params.items() if key.startswith(TRAINABLE_PREFIXES)}
    frozen = {key: value for key, value in agent.params.items() if not key.startswith(TRAINABLE_PREFIXES)}
    optimizer, update, loss, _ = sequence_functions(agent.model, args.world_learning_rate, args.actor_learning_rate,
        brake_weight=args.brake_row_weight, slow_turn_weight=args.slow_turn_row_weight)
    state = jax.jit(optimizer.init)(params)
    carry = agent.init_train(args.batch_size)[:3]
    sampler = SequenceBatches(episodes, args.batch_size, args.sequence_length, args.seed, args.mirror_probability)
    from embodied.jax import internal
    put = lambda value: internal.device_put(value, agent.train_mirrored)
    make_seed = lambda index: put(np.random.SeedSequence([int(config.seed), args.seed, index, 713]).generate_state(2))
    report_batch, report_trace = sampler.next()
    report_batch, report_carry, report_seed = put(report_batch), carry, make_seed(0)
    _, (_, before) = loss(params, frozen, report_carry, report_batch, report_seed)
    before = finite_metrics(before)
    stage = {'stage_type': 'joint_world_model_sequence_imitation', 'source': provenance,
        'start_step': int(step), 'end_step': int(step), 'source_checkpoint_sha256': source_digest,
        'new_online_environment_observations': 0, 'imports': imports,
        'native_counters_preserved': saved_counters, 'reset_state_preserved': reset_before,
        'objective': {'native_world_model_weight': 1., 'native_actor_nll_weight': 1.,
            'steer_mean_mse_weight': 10., 'pedal_mean_mse_weight': 1.,
            'imitation_row_weight': '1 + 4 * min(abs(target_steer) / 0.1, 1)',
            'negative_pedal_multiplier': args.brake_row_weight,
            'slow_turn_multiplier': args.slow_turn_row_weight,
            'slow_turn_condition': 'Observed speed <16 m/s and abs(target_steer)>=0.05; no route input'},
        'trainable_prefixes': list(TRAINABLE_PREFIXES), 'frozen_features': False,
        'sampling': {'whole_episode_shuffled_lanes': True, 'batch_size': args.batch_size,
            'sequence_length': args.sequence_length, 'seed': args.seed,
            'mirror_probability': args.mirror_probability, 'mirror_scope': 'whole_episode_per_lane',
            'mirror_transform': 'flip image width; negate yaw, target steer and previous executed steer',
            'fresh_posterior_seed_per_update': True, 'true_episode_resets_only': True,
            'detached_chunk_carry': 'Full prior history; carry computed before preceding parameter update',
            'forced_rows': 'Retained in dynamics history, excluded from imitation',
            'padding': 'Masked from all losses; terminal rows masked from imitation only'},
        'optimizer': {'kind': 'Separate Adam per world/actor group, each gradient norm clipped at 1',
            'world_learning_rate': args.world_learning_rate, 'actor_learning_rate': args.actor_learning_rate},
        'native_optimizer_policy': 'Native moments unchanged despite new model weights; online RL requires a separate reviewed stage',
        'requested_joint_updates': args.updates, 'joint_updates': 0,
        'frozen_parameters_sha256_before': frozen_before, 'parameter_groups_before': groups_before,
        'fitting_metrics_before': before, 'fitting_window': report_trace,
        'fitting_metrics_scope': 'Same TRAIN sequence, initial state and posterior seed; not driving or held-out performance'}
    run = {**source_run, 'logdir': str(outdir), 'platform': args.platform, 'source': provenance,
        'training_source_segments': source_segments(source_run, provenance, imports, stage),
        'evidence_kind': 'joint_imitation_assisted_dreamer', 'behavior_cloning_assisted': True,
        'demonstration_assisted': True,
        'demonstration_policy_source': imports[0]['policy_source'] if len(imports) == 1 else 'multiple_validated_actual_RISE_sources',
        'demonstration_policy_sources': [item['policy_source'] for item in imports],
        'behavior_cloning_updates': source_run.get('behavior_cloning_updates', 0),
        'joint_supervised_updates': source_run.get('joint_supervised_updates', 0)}
    write_json(outdir / 'run.json', run)
    write_json(outdir / 'summary.json', {'status': 'running', 'stage_type': stage['stage_type'], 'driving_success_claim': False})
    started, completed, error = time.monotonic(), 0, None
    def stop(signum, frame):
        raise InterruptedError(f'Sequence fitting interrupted by signal {signum}')
    old_handlers = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        with (outdir / 'sequence_metrics.jsonl').open('w', buffering=1) as metrics_file:
            for index in range(1, args.updates + 1):
                batch, trace = (report_batch, report_trace) if index == 1 else sampler.next()
                new_params, new_state, new_carry, metrics = update(params, frozen, state, carry, put(batch), make_seed(index))
                metrics = finite_metrics(metrics)
                params, state, carry, completed = new_params, new_state, new_carry, index
                metrics_file.write(json.dumps({'joint_update': index, 'native_updates': saved_counters['updates'],
                    'metrics': metrics, 'sequences': trace, 'wall_seconds': time.monotonic()-started}, allow_nan=False)+'\n')
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        for number, handler in old_handlers.items():
            signal.signal(number, handler)
        for key, value in params.items():
            if not np.isfinite(np.asarray(jax.device_get(value))).all():
                raise FloatingPointError(f'Non-finite joint parameter {key}')
            agent.params[key] = jax.device_put(value, agent.train_params_sharding[key])
        frozen_after = parameter_digest(agent.params, TRAINABLE_PREFIXES, exclude=True)
        if frozen_after != frozen_before or resets.save() != reset_before or agent.save()['counters'] != saved_counters:
            raise RuntimeError('Joint stage changed frozen parameters or native counters')
        checkpoint.save()
        if file_hashes(outdir / 'replay', '*.npz') != replay_before or file_hashes(source) != source_before:
            raise RuntimeError('Joint stage changed copied replay or source learner')
        _, (_, after) = loss(params, frozen, report_carry, report_batch, report_seed)
        stage.update(joint_updates=completed, wall_seconds=time.monotonic()-started,
            frozen_parameters_sha256_after=frozen_after,
            parameter_groups_after={prefix: parameter_digest(agent.params, (prefix,)) for prefix in TRAINABLE_PREFIXES},
            fitting_metrics_after=finite_metrics(after), source_files_unchanged=True,
            source_files_count=len(source_before), replay_files_unchanged=True)
        stage['jax_device_memory_stats'] = agent.train_devices[0].memory_stats()
        stage['memory_stats_scope'] = 'JAX allocator only; None means this device exposes no memory counters'
        run['behavior_cloning_updates'] += completed
        run['joint_supervised_updates'] += completed
        write_json(outdir / 'run.json', run)
        with (outdir / 'sequence_optimizer.pkl').open('wb') as stream:
            pickle.dump({'schema_version': 1, 'joint_updates': completed, 'state': jax.device_get(state),
                'sampler': sampler.state(), 'carry': jax.device_get(carry),
                'note': 'Audit state only; this command has no implicit resume mode'}, stream)
        summary = {'status': 'incomplete' if error else 'complete', 'error': error, **stage,
            'steps': int(step), 'updates': saved_counters['updates'], 'new_updates': 0,
            'behavior_cloning_updates': run['behavior_cloning_updates'],
            'joint_supervised_updates': run['joint_supervised_updates'],
            'checkpoint': str(checkpoint.latest()), 'checkpoint_sha256': checkpoint_digest(checkpoint.latest()),
            'driving_success_claim': False}
        write_json(outdir / 'summary.json', summary)
        print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()

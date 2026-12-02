"""Labelled demonstration replay updates with the normal Dreamer objective.

This updates the world model, actor, and critic. It is not behavior cloning.
All evaluation must use a separately restored learned actor.
"""
import argparse
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import elements
import portal
from corsa_env.reset import EnvResetState, recover_legacy_next_reset
from .common import (agent_for, environment, replay_for, stream_for,
                     scalar_metrics, source_provenance, write_json, validate_training_dataset)
from .demonstrations import dataset_episodes, import_replay
from .evaluate import checkpoint_digest


def copy_run(source, target):
    """Copy a complete learner without changing its source evidence."""
    source, target = Path(source).resolve(), Path(target).resolve()
    if target == source or target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError('Source and output learner directories must be separate')
    if target.exists():
        raise ValueError('Output learner directory must not exist')
    for name in ('config.yaml', 'run.json', 'ckpt/latest'):
        if not (source / name).exists():
            raise ValueError(f'Incomplete source learner: missing {name}')
    if not list((source / 'replay').glob('*.npz')):
        raise ValueError('Source learner replay is missing')
    shutil.copytree(source, target)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run', required=True)
    p.add_argument('--dataset', required=True)
    p.add_argument('--logdir', required=True)
    p.add_argument('--platform', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--updates', type=int, default=1000)
    p.add_argument('--max-demonstration-steps', type=int, default=20000)
    p.add_argument('--save-every', type=float, default=300.)
    args = p.parse_args(argv)
    if args.updates < 2 or args.max_demonstration_steps < 1 or args.save_every <= 0:
        p.error('At least two updates, positive demonstration limit, and save interval are required')
    source, outdir = Path(args.source_run).resolve(), Path(args.logdir).resolve()
    source_run = json.loads((source / 'run.json').read_text())
    validate_training_dataset(source_run, args.dataset)
    shape_env = environment(SimpleNamespace(**source_run))
    # Validate every file before copying a large learner or starting JAX.
    checked_steps = [metadata['steps'] for metadata, _ in
                     dataset_episodes(args.dataset, shape_env.obs_space)]
    if checked_steps[0] > args.max_demonstration_steps:
        p.error('No whole first demonstration episode fits the import limit')
    copy_run(source, outdir)
    config = elements.Config.load(outdir / 'config.yaml').update({
        'logdir': str(outdir), 'jax.platform': args.platform})
    config.save(outdir / 'config.yaml')
    portal.setup(ipv6=False)
    agent = agent_for(config, shape_env)
    shape_env.close()
    replay, step = replay_for(config), elements.Counter()
    # These objects hold only counters. They never connect to the simulator.
    envs = [environment(SimpleNamespace(**source_run), i)
            for i in range(source_run.get('envs', 1))]
    reset_state = EnvResetState(envs)
    checkpoint = elements.Checkpoint(outdir / 'ckpt', keep=2, step=step)
    checkpoint.agent, checkpoint.replay, checkpoint.step = agent, replay, step
    checkpoint.env_resets = reset_state
    loaded = checkpoint.latest()
    source_digest = checkpoint_digest(loaded)
    checkpoint.load(loaded, keys=['agent', 'replay', 'step'])
    if int(step) and not len(replay):
        raise RuntimeError('Copied learner has no readable replay sequences')
    if (loaded / 'env_resets.pkl').exists():
        checkpoint.load(loaded, keys=['env_resets'])
    else:
        envs[0].episode = recover_legacy_next_reset(
            outdir / 'metrics.jsonl', int(step), source_run) - 1
    reset_before = reset_state.save()
    updates_at_start, observations_before = int(agent.n_updates), len(replay)
    started = time.monotonic()
    imported = import_replay(agent, replay, args.dataset, args.max_demonstration_steps)
    if len(replay) < config.batch_size * config.batch_length:
        raise ValueError('Not enough replay sequences for a native training batch')
    segment = {'stage_type': 'demonstration_replay_updates', 'start_step': int(step),
        'end_step': int(step), 'resumed': False, 'source': source_provenance(),
        'source_checkpoint_sha256': source_digest, 'start_updates': updates_at_start,
        'requested_updates': args.updates, 'import': imported,
        'new_online_environment_observations': 0,
        'objective': 'Unchanged Dreamer world model, actor, and critic losses; no behavior cloning',
        'sampling': 'Native replay: newly imported online queue first, then uniform stored sequences',
        'replay_sequences_before': observations_before, 'replay_sequences_after': len(replay),
        'reset_seed_method': 'not_applicable_no_environment_steps',
        'reset_state_preserved': reset_before}
    history = list(source_run.get('training_source_segments', [{
        'start_step': 0, 'source': source_run.get('source'),
        'requested_stop_step': source_run.get('steps'), 'resumed': False,
        'environment': {key: source_run.get(key) for key in (
            'backend', 'tracks', 'size', 'max_episode_steps', 'random_start', 'initial_speed_mps')}}]))
    history.append(segment)
    run = {**source_run, 'logdir': str(outdir), 'platform': args.platform,
        'source': segment['source'], 'training_source_segments': history,
        'evidence_kind': 'demonstration_assisted_dreamer',
        'demonstration_assisted': True, 'demonstration_policy_source': imported['policy_source']}
    write_json(outdir / 'run.json', run)
    write_json(outdir / 'summary.json', {'stage_type': segment['stage_type'],
        'status': 'running', 'steps': int(step), 'updates_at_start': updates_at_start,
        'requested_updates': args.updates, 'driving_success_claim': False})
    train_stream = iter(agent.stream(stream_for(config, replay)))
    carry, last_metrics = agent.init_train(config.batch_size), {}
    last_save = time.monotonic()
    with (outdir / 'metrics.jsonl').open('a', buffering=1) as metrics_file:
        for _ in range(args.updates):
            carry, outputs, metrics = agent.train(carry, next(train_stream))
            if 'replay' in outputs:
                replay.update(outputs['replay'])
            last_metrics = scalar_metrics(metrics) or last_metrics
            metrics_file.write(json.dumps({'type': 'demonstration_update',
                'step': int(step), 'updates': int(agent.n_updates),
                'metrics_update': int(agent.n_updates) - 1 if metrics else None,
                'run_start_step': int(step), 'wall_seconds_since_loop_start': time.monotonic() - started,
                'metrics': last_metrics}, allow_nan=False) + '\n')
            if time.monotonic() - last_save >= args.save_every:
                checkpoint.save()
                last_save = time.monotonic()
        # Native train() returns the previous asynchronous result. Check the
        # final update too; otherwise a failure in update N could go unnoticed.
        if agent.pending_outs:
            outputs = agent._take_outs(agent.pending_outs)
            agent.pending_outs = None
            if 'replay' in outputs:
                replay.update(outputs['replay'])
        if agent.pending_mets:
            last_metrics = scalar_metrics(agent._take_outs(agent.pending_mets))
            agent.pending_mets = None
            metrics_file.write(json.dumps({'type': 'demonstration_final_metrics',
                'step': int(step), 'updates': int(agent.n_updates),
                'metrics_update': int(agent.n_updates), 'metrics': last_metrics,
                'run_start_step': int(step),
                'wall_seconds_since_loop_start': time.monotonic() - started}, allow_nan=False) + '\n')
    if reset_state.save() != reset_before:
        raise RuntimeError('Offline stage unexpectedly changed reset counters')
    if int(agent.n_updates) != updates_at_start + args.updates or not last_metrics:
        raise RuntimeError('Offline update count or finite metrics check failed')
    checkpoint.save()
    segment.update(end_updates=int(agent.n_updates), wall_seconds=time.monotonic() - started)
    write_json(outdir / 'run.json', run)
    memory = agent.train_devices[0].memory_stats()
    summary = {'stage_type': segment['stage_type'], 'status': 'complete', 'steps': int(step),
        'updates': int(agent.n_updates), 'new_updates': args.updates,
        'new_online_environment_observations': 0, 'import': imported,
        'wall_seconds': time.monotonic() - started, 'last_metrics': last_metrics,
        'final_metrics_update': int(agent.n_updates),
        'source_checkpoint_sha256': source_digest,
        'checkpoint_sha256': checkpoint_digest(checkpoint.latest()),
        'checkpoint': str(checkpoint.latest()), 'driving_success_claim': False,
        'backend': source_run['backend'], 'model': source_run['model'],
        'jax_device_memory_bytes': (None if memory is None else {
            key: int(value) for key, value in memory.items()
            if isinstance(value, (int, np.integer))}),
        'jax_memory_scope': 'JAX allocator only; excludes Chromium and other GPU users'}
    write_json(outdir / 'summary.json', summary)
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()

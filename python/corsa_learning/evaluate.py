"""Fixed-start closed-loop evaluation and true action-conditioned prediction export."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import elements
import embodied.jax.internal as dreamer_internal
import portal
from .common import parser, environment, agent_for, write_json, UPSTREAM_SHA, source_provenance
from .video import encode_video, observed_frames, prediction_frames
from .policy import PolicyReadout


def checkpoint_digest(path):
    digest = hashlib.sha256()
    files = sorted(Path(path).glob('agent*.pkl'))
    if not files:
        raise FileNotFoundError(f'No agent checkpoint files in {path}')
    for file in files:
        with file.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
    return digest.hexdigest()


def valid_lap(info, observation=None):
    if info.get('environment') == 'actual_librecorsa_drive_session_v1':
        from corsa_env.game_lap import valid_native_lap
        return bool(observation is not None and observation.get('is_last')
            and observation.get('is_terminal') and valid_native_lap(info))
    return (info.get('lap_count', 0) >= 1 and info.get('lap_valid') is True
        and info.get('termination_reason') == 'lap_complete'
        and info.get('completed_checkpoints') == 16
        and info.get('mode') == 'agent' and info.get('controller_kind') == 'external_agent')


def prediction_start_steps(value):
    try:
        starts = [int(part.strip()) for part in value.split(',')]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected comma-separated non-negative step indices') from exc
    if not starts or any(step < 0 for step in starts):
        raise argparse.ArgumentTypeError('Prediction start steps must be non-negative')
    return list(dict.fromkeys(starts))


def prediction_report_batch(agent, data, counter):
    for key, value in data.items():
        if not np.isfinite(value).all():
            raise FloatingPointError(f'Non-finite prediction input: {key}')
    # Agent.stream prefetch advances n_batches in a background worker. A single
    # deterministic report uses this pinned synchronous transform instead.
    batch = dreamer_internal.device_put(data, agent.train_sharded)
    return {**batch, 'seed': agent._seeds(counter, agent.train_mirrored)}


def export_predictions(agent, config, transitions, outdir, start_step=0, episode_index=0):
    if not isinstance(start_step, int) or isinstance(start_step, bool) or start_step < 0:
        raise ValueError('Prediction start_step must be a non-negative integer')
    if not isinstance(episode_index, int) or isinstance(episode_index, bool) or episode_index < 0:
        raise ValueError('Prediction episode_index must be a non-negative integer')
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    length, context = config.report_length, config.replay_context
    if length < 2:
        raise ValueError('Prediction reports need at least one observed and one future frame')
    count = length + context
    available = max(0, len(transitions) - start_step)
    report_counter = 1000000000000 + episode_index * 1000000 + start_step
    metadata = {
        'sequence_prefix_start_step': start_step,
        'required_observations': count,
        'available_observations': available,
        'context_observations': context,
        'observed_warmup_steps': length // 2,
        'future_steps': length - length // 2,
        'decision_seconds': .04,
        'report_rng': {'seed': int(config.seed), 'counter': report_counter,
            'episode_index': episode_index,
            'schedule': 'counter=1000000000000+episode_index*1000000+sequence_prefix_start_step',
            'seed_source': 'Evaluation config.seed; independent of restored training counters',
            'policy_counters_changed': False},
        'trajectory_observation_indices': [start_step + context, start_step + count - 1],
        'first_predicted_observation_index': start_step + context + length // 2,
        'first_future_action_index': start_step + context + length // 2 - 1,
        'future_action_indices': [start_step + context + length // 2 - 1,
                                  start_step + count - 2],
        'window_start_step': start_step + context,
        'origin_step': start_step + context + length // 2,
        'last_observed_step': start_step + context + length // 2 - 1,
        'recurrent_context': {
            'source': 'Saved actor posterior state' if context else 'Zero initial state',
            'observation_history_indices': [0, start_step + context - 1] if context else None,
            'description': ('The saved recurrent state includes earlier episode observations through '
                            'the context prefix. It is not reconstructed from this short video alone.'
                            if context else 'No saved recurrent context is used.')},
    }
    if available < count:
        metadata.update(available=False, reason='Window extends beyond the recorded episode')
        write_json(outdir / 'prediction.json', metadata)
        return metadata
    window = transitions[start_step:start_step + count]
    if (any(bool(row['is_first']) for row in window[1:]) or
            any(bool(row['is_last']) for row in window[:-1])):
        metadata.update(available=False, reason='Window crosses an episode boundary')
        write_json(outdir / 'prediction.json', metadata)
        return metadata
    # One contiguous episode, with its actor-produced recurrent replay entries.
    # Repeated batch entries satisfy the checkpoint batch shape, not extra samples.
    sequence = {key: np.stack([row[key] for row in window]) for key in window[0]}
    data = {key: np.repeat(value[None], config.batch_size, axis=0)
            for key, value in sequence.items()}
    data['stepid'] = np.zeros((config.batch_size, count, 20), np.uint8)
    data['consec'] = np.zeros((config.batch_size, count), np.int32)
    if int(agent.config.seed) != int(config.seed):
        raise ValueError('Prediction config.seed must match the loaded agent seed')
    batch = prediction_report_batch(agent, data, report_counter)
    _, metrics = agent.report(agent.init_report(config.batch_size), batch)
    grid = metrics['openloop/image']
    encode_video(outdir / 'predicted-vs-actual.mp4',
                 prediction_frames(grid, sequence['image'].shape[1], length,
                                   first_observation_step=start_step + context))
    np.savez_compressed(outdir / 'prediction-report.npz', openloop_image=grid,
                        actions=sequence['action'],
                        action_indices=np.arange(start_step, start_step + count),
                        observation_indices=np.arange(start_step + context, start_step + count))
    size = sequence['image'].shape[1]
    future = grid[length // 2:length]
    actual = future[:, 2:2 + size, 2:2 + size].astype(np.float32)
    predicted = future[:, 2 + size:2 + size * 2, 2:2 + size].astype(np.float32)
    difference = predicted - actual
    # Hold the final actual warm-up frame fixed. This baseline sees no future
    # pixels and uses exactly the same future targets as the learned decoder.
    last_observed = grid[length // 2 - 1, 2:2 + size, 2:2 + size].astype(np.float32)
    persistence_difference = last_observed[None] - actual
    horizons = sorted({1, min(5, len(future)), min(10, len(future)),
                       min(20, len(future)), len(future)})
    metadata.update({'available': True, 'source': 'native Dreamer Agent.report openloop/image',
        'future_seconds': (length - length // 2) * .04,
        'native_image_size': list(sequence['image'].shape[1:]),
        'future_action_source': 'Recorded actions from this same evaluation episode',
        'prediction_error': {'scale': 'uint8 decoded pixels (0..255)',
            'future_mae': float(np.abs(difference).mean()),
            'future_mse': float(np.square(difference).mean()),
            'persistence_definition': 'Repeat the last observed actual frame for every future step',
            'persistence_reference_observation_index': metadata['last_observed_step'],
            'persistence_mae': float(np.abs(persistence_difference).mean()),
            'persistence_mse': float(np.square(persistence_difference).mean()),
            'persistence_by_horizon': [{'steps': h, 'seconds': h * .04,
                'mae': float(np.abs(persistence_difference[h - 1]).mean()),
                'mse': float(np.square(persistence_difference[h - 1]).mean())} for h in horizons],
            'by_horizon': [{'steps': h, 'seconds': h * .04,
                'mae': float(np.abs(difference[h - 1]).mean()),
                'mse': float(np.square(difference[h - 1]).mean())} for h in horizons]},
        'alignment': 'action[t] drives image[t] to image[t+1]; native report shifts recorded actions once',
        'conditioning': 'Restore recorded recurrent context, observe warm-up images, then imagine using recorded future actions',
        'online_planning': False, 'interpolation_or_generated_replacement_frames': False})
    write_json(outdir / 'prediction.json', metadata)
    return metadata


def export_prediction_windows(agent, config, transitions, outdir, start_steps, episode_index=0):
    outdir = Path(outdir)
    windows = []
    legacy = {'available': False, 'reason': 'The initial prediction window was not requested'}
    for start in start_steps:
        relative = Path('.') if start == 0 else Path('predictions') / f'step-{start:06d}'
        metadata = export_predictions(agent, config, transitions, outdir / relative, start, episode_index)
        if start == 0:
            legacy = metadata
        entry = {key: metadata[key] for key in (
            'sequence_prefix_start_step', 'available', 'window_start_step', 'origin_step',
            'last_observed_step', 'trajectory_observation_indices', 'future_action_indices')}
        entry['metadata_path'] = (relative / 'prediction.json').as_posix()
        entry['video_path'] = ((relative / 'predicted-vs-actual.mp4').as_posix()
                               if metadata['available'] else None)
        entry['arrays_path'] = ((relative / 'prediction-report.npz').as_posix()
                                if metadata['available'] else None)
        if not metadata['available']:
            entry['reason'] = metadata['reason']
        windows.append(entry)
    index = {'version': 1, 'decision_seconds': .04,
             'requested_start_steps': list(start_steps), 'windows': windows}
    write_json(outdir / 'prediction-index.json', index)
    return legacy, index


def main(argv=None):
    p = parser(__doc__)
    p.add_argument('--checkpoint', required=True, help='Training run ckpt directory')
    p.add_argument('--episodes', type=int, default=3)
    p.add_argument('--predictions', action='store_true')
    p.add_argument('--prediction-start-steps', type=prediction_start_steps, default=[0],
                   help='Comma-separated prediction prefix starts in the recorded episode (default: 0)')
    p.add_argument('--no-video', action='store_true')
    p.add_argument('--action-readout', choices=['sample', 'mean'], default='sample',
                   help='Mean is a separate actor readout; latent posterior remains stochastic')
    args = p.parse_args(argv)
    if args.episodes <= 0:
        p.error('episodes must be positive')
    checkpoint_root = Path(args.checkpoint).resolve()
    training_run = json.loads((checkpoint_root.parent / 'run.json').read_text())
    if ('game' in (args.backend, training_run.get('backend'))
            and args.backend != training_run.get('backend')):
        raise ValueError('Actual-game evaluation requires a checkpoint trained on the actual game')
    args.size = training_run['size']
    config = elements.Config.load(checkpoint_root.parent / 'config.yaml')
    config = config.update({'logdir': str(Path(args.logdir).resolve()),
        'seed': args.seed, 'jax.platform': args.platform, 'jax.prealloc': False})
    if args.platform == 'cpu':
        config = config.update({'jax.compute_dtype': 'float32'})
    outdir = Path(config.logdir)
    outdir.mkdir(parents=True, exist_ok=True)
    portal.setup(ipv6=False)
    shape_env = environment(args)
    agent = agent_for(config, shape_env)
    shape_env.close()
    checkpoint = elements.Checkpoint(checkpoint_root, write=False)
    checkpoint.agent = agent
    checkpoint_path = checkpoint.latest()
    if checkpoint_path is None:
        raise FileNotFoundError(f'No checkpoint in {checkpoint_root}')
    checkpoint.load(checkpoint_path, keys=['agent'])
    digest = checkpoint_digest(checkpoint_path)
    policy = PolicyReadout(agent, args.action_readout)
    results = []
    for episode in range(args.episodes):
        folder = outdir / f'episode-{episode:03d}'
        folder.mkdir(exist_ok=True)
        env = environment(args, episode)
        env.tracks = (args.tracks.split(',')[episode % len(args.tracks.split(','))],)
        policy_action_start = episode * 1000000
        with agent.n_actions.lock:
            agent.n_actions.value = policy_action_start
        carry = agent.init_policy(1)
        action = {'action': np.zeros(2, np.float32), 'reset': True}
        transitions, states, latencies = [], [], []
        score = 0.
        native_recorder = None
        if args.backend == 'game' and not args.no_video:
            from .native_video import NativeCanvasRecorder
            native_recorder = NativeCanvasRecorder(folder)
        try:
            while True:
                obs = env.step(action)
                if args.backend == 'game':
                    expected_profile = training_run.get('actual_game_profile')
                    if not expected_profile or env.profile != expected_profile:
                        raise RuntimeError('Actual-game evaluation profile differs from its checkpoint')
                if native_recorder:
                    native_recorder.add(env.capture_native(), env.state, env.info, obs['image'])
                started = time.perf_counter()
                carry, acts, outputs = policy(carry,
                    {key: value[None] for key, value in obs.items()})
                latencies.append(time.perf_counter() - started)
                transition = {**obs, **{k: v[0] for k, v in acts.items()},
                              **{k: v[0] for k, v in outputs.items()}}
                transitions.append(transition)
                states.append({'state': env.state, 'info': env.info})
                score += float(obs['reward'])
                action = {'action': acts['action'][0], 'reset': False}
                if obs['is_last']:
                    break
            if native_recorder:
                native_recorder.close()
            images = np.stack([row['image'] for row in transitions])
            np.savez_compressed(folder / 'trajectory.npz',
                **{key: np.stack([row[key] for row in transitions]) for key in transitions[0]})
            write_json(folder / 'states.json', states)
            if not args.no_video:
                method = 'Dreamer + BC' if training_run.get('behavior_cloning_assisted') else 'Dreamer'
                caption = f'{method} | {args.action_readout} | RL {int(agent.n_updates)}'
                if training_run.get('behavior_cloning_assisted'):
                    caption += f" | BC {training_run['behavior_cloning_updates']}"
                encode_video(folder / 'actual.mp4', observed_frames(images, caption))
            result = {'episode': episode, 'seed': args.seed + episode * 100000,
                'environment_seed': args.seed + episode * 100000,
                'policy_seed': config.seed, 'policy_action_counter_start': policy_action_start,
                'policy_action_counter_end': int(agent.n_actions),
                'track_id': env.info['track_id'], 'steps': len(transitions) - 1,
                'return': score, 'lap_count': env.info.get('lap_count', 0),
                'valid_lap': valid_lap(env.info, obs), 'simulation_time_s': env.state['sim_time'],
                'terminated': bool(obs['is_terminal']), 'final_info': env.info,
                'policy_latency_ms_median': float(np.median(latencies[1:] or latencies) * 1000),
                'policy_latency_ms_p95': float(np.percentile(latencies[1:] or latencies, 95) * 1000),
                'fixed_start': True, 'action_readout': args.action_readout,
                'behavior_cloning_assisted': training_run.get('behavior_cloning_assisted', False)}
            if args.backend == 'game':
                result.update(native_lap_time_ms=(env.info.get('native_lap_summary') or {}).get('lapTimeMs'),
                    actual_game_profile=env.profile, native_canvas_video='native-canvas.mp4' if native_recorder else None,
                    native_canvas_frame_index='native-canvas-frames.jsonl' if native_recorder else None)
            if args.predictions:
                result['predictions'], prediction_index = export_prediction_windows(
                    agent, config, transitions, folder, args.prediction_start_steps, episode)
                result['prediction_windows'] = prediction_index['windows']
                result['prediction_index_path'] = 'prediction-index.json'
            results.append(result)
            write_json(folder / 'result.json', result)
        finally:
            if native_recorder:
                native_recorder.close()
            env.close()
    completed = sum(row['valid_lap'] for row in results)
    n = len(results)
    proportion, z = completed / n, 1.96
    center = (proportion + z*z / (2*n)) / (1 + z*z/n)
    half = z * np.sqrt(proportion * (1-proportion)/n + z*z/(4*n*n)) / (1+z*z/n)
    policy_label = ('Dreamer native recurrent actor (sampled)' if args.action_readout == 'sample'
                    else 'Dreamer recurrent actor with action-mean readout')
    summary = {'policy': policy_label, 'action_readout': args.action_readout,
        'posterior_latent_sampling': 'Native stochastic posterior with recorded PRNG counter',
        'previous_action_feedback': 'Actual selected action readout; environment applies documented clipping',
        'trajectory_action_semantics': ('Raw Gaussian proposals; each component is clipped to [-1,1] by both the environment and RSSM'
            if args.action_readout == 'sample' else 'Bounded actor means selected for execution'),
        'executed_action_sidecar': 'states.json state.requested_action at observation t+1 records the bounded control selected at t',
        'checkpoint_sha256': digest, 'training_updates': int(agent.n_updates),
        'checkpoint_id': checkpoint_path.name,
        'policy_rng_schedule': 'seed=policy_seed; action counter=episode_index*1000000+step_index',
        'dreamer_sha': UPSTREAM_SHA, 'backend': args.backend,
        'demonstration_assisted': training_run.get('demonstration_assisted', False),
        'demonstration_policy_source': training_run.get('demonstration_policy_source'),
        'behavior_cloning_assisted': training_run.get('behavior_cloning_assisted', False),
        'behavior_cloning_updates': training_run.get('behavior_cloning_updates', 0),
        'evaluation_source': source_provenance(), 'training_source': training_run.get('source'),
        'training_source_segments': training_run.get('training_source_segments',
            [{'start_step': 0, 'source': training_run.get('source')}]),
        'lap_successes': completed, 'episodes': n, 'lap_success_rate': proportion,
        'lap_success_wilson_95': [max(0., center-half), min(1., center+half)],
        'evaluation': results, 'training_writes': False,
        'initial_speed_mps': args.initial_speed_mps, 'random_start': False,
        'teacher_enabled': False, 'control_limits': {'steer': [-1, 1], 'signed_pedal': [-1, 1]},
        'agent_speed_cap_mps': None,
        'time_mode': 'Fixed simulator time; policy wall-time does not advance physics'}
    write_json(outdir / 'evaluation.json', summary)
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()

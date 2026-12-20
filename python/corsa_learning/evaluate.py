"""Fixed-start closed-loop evaluation and true action-conditioned prediction export."""
import argparse
import hashlib
import json
import signal
import time
from pathlib import Path
import numpy as np
import elements
import embodied.jax.internal as dreamer_internal
import portal
from .common import parser, environment, agent_for, write_json, UPSTREAM_SHA, source_provenance
from .video import encode_video, observed_frames, prediction_frames
from .policy import PolicyReadout
from corsa_env import ROOT
from corsa_env.game_profiles import (HELDOUT_PROFILE, HELDOUT_TRACK, HELDOUT_APP_COMMIT,
    TRAIN_APP_COMMIT, TRANSFER_PROFILE, ALLOWED_VENUE_DIFFERENCES, validate_evaluation_profile)


class EvaluationStopped(RuntimeError):
    pass


def save_incomplete_attempt(folder, observations, transitions, states, metadata, error, env, action):
    """Retain observed facts without inventing an action, next frame or finish."""
    folder = Path(folder)
    if (folder / 'result.json').exists():
        # A signal after a completed result must not replace that result.
        write_json(folder / 'post_result_error.json', {'error': f'{type(error).__name__}: {error}'})
        return
    old_handlers = {number: signal.signal(number, signal.SIG_IGN)
                    for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        write_json(folder / 'states.json', states)
        if observations:
            np.savez_compressed(folder / 'observations.npz',
                **{key: np.stack([row[key] for row in observations]) for key in observations[0]})
        if transitions:
            np.savez_compressed(folder / 'trajectory.npz',
                **{key: np.stack([row[key] for row in transitions]) for key in transitions[0]})
        write_json(folder / 'result.json', {**metadata, 'status': 'incomplete', 'episode_complete': False,
            'valid_lap': False, 'terminated': False, 'error': f'{type(error).__name__}: {error}',
            'observations_recorded': len(observations), 'actor_transitions_recorded': len(transitions),
            'steps': max(0, len(observations) - 1), 'termination_reason': 'incomplete_runtime_error',
            'last_accepted_state': env.state, 'final_info': env.info,
            'last_requested_action': np.asarray(action['action']).tolist(),
            'last_request_was_reset': bool(action['reset']),
            'last_raw_bridge_response': getattr(env, 'last_transition', None),
            'observation_note': 'Raw accepted observations are in observations.npz; no synthetic terminal frame was added'})
    finally:
        for number, handler in old_handlers.items():
            signal.signal(number, handler)


def evaluation_environment(args, index=0, allow_test_actions=False):
    if args.game_evaluation_profile == 'training':
        return environment(args, index)
    from corsa_env.game import GameEnv
    return GameEnv(seed=args.seed + index * 100000, tracks=args.tracks.split(','), size=args.size,
        max_steps=args.max_episode_steps, initial_speed_mps=args.initial_speed_mps,
        game_url=args.game_url, evaluation_profile=args.game_evaluation_profile,
        game_app_root=args.game_app_root, allow_test_actions=allow_test_actions)


def validate_frozen_test(args, training_run, digest, checkpoint_id, native_updates, evaluation_source):
    """Check the preselected identity and settings before a held-out actor call."""
    if not args.heldout_protocol:
        raise ValueError('Held-out evaluation needs --heldout-protocol frozen before the first test')
    protocol_path = ROOT / 'docs/protocols/actual-game-v2.json'
    declared = json.loads(protocol_path.read_text())
    freeze_path = Path(args.heldout_protocol)
    freeze = json.loads(freeze_path.read_text())
    test = declared['test']
    if (freeze.get('schema_version') != 1 or freeze.get('status') != 'frozen_before_test'
            or freeze.get('protocol_sha256') != hashlib.sha256(protocol_path.read_bytes()).hexdigest()):
        raise ValueError('Frozen test record must reference the declared actual-game protocol')
    expected_args = {'backend': 'game', 'tracks': HELDOUT_TRACK, 'episodes': test['episodes'],
        'action_readout': test['action_readout'], 'seed': test['policy_seed'],
        'max_episode_steps': test['max_episode_steps'], 'initial_speed_mps': test['initial_speed_mps'],
        'prediction_start_steps': declared['prediction']['sequence_prefix_start_steps'],
        'predictions': True, 'no_video': False, 'size': 64}
    if any(getattr(args, key) != value for key, value in expected_args.items()):
        raise ValueError('Held-out command differs from the predeclared test settings')
    if (declared['training']['app_commit'] != TRAIN_APP_COMMIT or test['app_commit'] != HELDOUT_APP_COMMIT
            or training_run.get('backend') != 'game' or training_run.get('tracks') != 'rwanda_official_short'
            or training_run.get('source', {}).get('simulator_commit') != TRAIN_APP_COMMIT
            or evaluation_source.get('project_has_uncommitted_changes') is not False):
        raise ValueError('Held-out test requires a frozen RISE-only actual-game training source')
    segments = training_run.get('training_source_segments', [])
    for segment in segments:
        if (segment.get('source', {}).get('simulator_commit') != TRAIN_APP_COMMIT
                or segment.get('environment', {}).get('backend', 'game') != 'game'):
            raise ValueError('Training history includes an undeclared app or synthetic environment')
    dataset_hashes = sorted({segment['import']['dataset_manifest_sha256'] for segment in segments
        if segment.get('import', {}).get('dataset_manifest_sha256')})
    identities = {'checkpoint_sha256': digest, 'checkpoint_id': checkpoint_id,
        'training_project_commit': training_run['source']['project_commit'],
        'evaluation_project_commit': evaluation_source['project_commit'],
        'training_dataset_manifest_sha256': dataset_hashes,
        'native_dreamer_update_count': native_updates,
        'imitation_update_count': training_run.get('behavior_cloning_updates', 0)}
    if any(freeze.get(key) != value for key, value in identities.items()):
        raise ValueError('Frozen test checkpoint, source, data or update identity differs')
    selected = freeze.get('selected_rise_development_result', {})
    selected_hash = selected.get('sha256', '') if isinstance(selected, dict) else ''
    if (not isinstance(selected, dict) or selected.get('track_id') != 'rwanda_official_short'
            or selected.get('checkpoint_sha256') != digest or len(selected_hash) != 64
            or any(char not in '0123456789abcdef' for char in selected_hash)):
        raise ValueError('Record the selected RISE development result and its exact checkpoint/hash')
    selected_path = (freeze_path.parent / selected.get('path', '')).resolve()
    if (not selected_path.is_relative_to(freeze_path.parent.resolve()) or not selected_path.is_file()
            or hashlib.sha256(selected_path.read_bytes()).hexdigest() != selected_hash):
        raise ValueError('Selected RISE development file is missing or differs from its frozen hash')
    development = json.loads(selected_path.read_text())
    if (development.get('checkpoint_sha256') != digest or development.get('backend') != 'game'
            or development.get('action_readout') != test['action_readout']
            or not development.get('evaluation')
            or any(row.get('track_id') != 'rwanda_official_short' for row in development['evaluation'])):
        raise ValueError('Selected development result is not this frozen actor readout on RISE')
    return {'record': freeze, 'sha256': hashlib.sha256(freeze_path.read_bytes()).hexdigest(),
            'declared_protocol': declared}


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


def run_evaluation(argv=None):
    p = parser(__doc__)
    p.add_argument('--checkpoint', required=True, help='Training run ckpt directory')
    p.add_argument('--episodes', type=int, default=3)
    p.add_argument('--predictions', action='store_true')
    p.add_argument('--prediction-start-steps', type=prediction_start_steps, default=[0],
                   help='Comma-separated prediction prefix starts in the recorded episode (default: 0)')
    p.add_argument('--no-video', action='store_true')
    p.add_argument('--action-readout', choices=['sample', 'mean'], default='sample',
                   help='Mean is a separate actor readout; latent posterior remains stochastic')
    p.add_argument('--game-evaluation-profile', choices=['training', HELDOUT_PROFILE, TRANSFER_PROFILE], default='training')
    p.add_argument('--game-app-root', help='Separate pinned held-out app source and downloaded assets')
    p.add_argument('--heldout-protocol', help='Frozen checkpoint record for the specified evaluation profile')
    args = p.parse_args(argv)
    if args.episodes <= 0:
        p.error('episodes must be positive')
    transfer = args.game_evaluation_profile == TRANSFER_PROFILE
    heldout = transfer or args.game_evaluation_profile == HELDOUT_PROFILE
    if heldout and (args.backend != 'game' or not args.heldout_protocol or not args.game_app_root):
        p.error('Held-out profile requires backend game, --heldout-protocol and --game-app-root')
    if not heldout and args.heldout_protocol:
        p.error('--heldout-protocol only applies to the explicit held-out profile')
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
    if outdir.exists() and any(outdir.iterdir()):
        raise ValueError('Evaluation output must be empty; preserve every earlier attempt')
    outdir.mkdir(parents=True, exist_ok=True)
    portal.setup(ipv6=False)
    shape_env = evaluation_environment(args)
    app_source = shape_env.app_source if heldout else None
    agent = agent_for(config, shape_env)
    shape_env.close()
    checkpoint = elements.Checkpoint(checkpoint_root, write=False)
    checkpoint.agent = agent
    checkpoint_path = checkpoint.latest()
    if checkpoint_path is None:
        raise FileNotFoundError(f'No checkpoint in {checkpoint_root}')
    checkpoint.load(checkpoint_path, keys=['agent'])
    digest = checkpoint_digest(checkpoint_path)
    evaluation_source = source_provenance()
    frozen_test = None
    if transfer:
        from .transfer import authorize
        frozen_test = authorize(args, digest, evaluation_source)
    elif heldout:
        frozen_test = validate_frozen_test(args, training_run, digest, checkpoint_path.name,
                                           int(agent.n_updates), evaluation_source)
    if frozen_test and not transfer:
        selected = frozen_test['record']['selected_rise_development_result']
        selected_bytes = (Path(args.heldout_protocol).parent / selected['path']).read_bytes()
        if hashlib.sha256(selected_bytes).hexdigest() != selected['sha256']:
            raise ValueError('Selected RISE result changed after freeze validation')
        (outdir / 'selected-rise-evaluation.json').write_bytes(selected_bytes)
        frozen_test['selected_development_artifact'] = {
            'path': 'selected-rise-evaluation.json', 'sha256': selected['sha256']}
    if frozen_test:
        write_json(outdir / 'frozen-test-protocol.json', frozen_test)
        write_json(outdir / 'heldout-app-source.json', app_source)
    visual_adapter = None
    if args.backend == 'game':
        import pickle
        from .visual_actor import VARIANT
        with (Path(str(checkpoint_path)) / 'agent.pkl').open('rb') as stream:
            visual_adapter = pickle.load(stream).get('visual_adapter')
        if training_run.get('visual_actor_variant') != (VARIANT if visual_adapter is not None else None):
            raise ValueError('The actor configuration differs from the checkpoint')
    policy = PolicyReadout(agent, args.action_readout, visual_adapter)
    if args.backend == 'game':
        from .audit_policy import policy_runtime
        runtime = policy_runtime(agent, config)
    results = []
    for episode in range(args.episodes):
        folder = outdir / f'episode-{episode:03d}'
        folder.mkdir(exist_ok=True)
        env = evaluation_environment(args, episode, allow_test_actions=bool(frozen_test))
        env.tracks = (args.tracks.split(',')[episode % len(args.tracks.split(','))],)
        policy_action_start = episode * 1000000
        with agent.n_actions.lock:
            agent.n_actions.value = policy_action_start
        carry = agent.init_policy(1)
        action = {'action': np.zeros(2, np.float32), 'reset': True}
        transitions, observations, states, latencies = [], [], [], []
        score = 0.
        native_recorder = None
        if args.backend == 'game' and not args.no_video:
            from .native_video import NativeCanvasRecorder
            native_recorder = NativeCanvasRecorder(folder)
        try:
            while True:
                obs = env.step(action)
                observations.append(obs)
                states.append({'state': env.state, 'info': env.info})
                if args.backend == 'game':
                    validate_evaluation_profile(training_run.get('actual_game_profile'),
                        env.profile, args.game_evaluation_profile)
                if native_recorder:
                    native_recorder.add(env.capture_native(), env.state, env.info, obs['image'])
                started = time.perf_counter()
                carry, acts, outputs = policy(carry,
                    {key: value[None] for key, value in obs.items()})
                latencies.append(time.perf_counter() - started)
                transition = {**obs, **{k: v[0] for k, v in acts.items()},
                              **{k: v[0] for k, v in outputs.items()}}
                transitions.append(transition)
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
                if visual_adapter:
                    method = 'Dreamer + visual BC'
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
                result.update(policy_runtime=runtime,
                    native_lap_time_ms=(env.info.get('native_lap_summary') or {}).get('lapTimeMs'),
                    actual_game_profile=env.profile, native_canvas_video='native-canvas.mp4' if native_recorder else None,
                    native_canvas_frame_index='native-canvas-frames.jsonl' if native_recorder else None,
                    game_evaluation_profile=args.game_evaluation_profile,
                    frozen_test_protocol_sha256=frozen_test['sha256'] if frozen_test else None)
            if args.predictions:
                result['predictions'], prediction_index = export_prediction_windows(
                    agent, config, transitions, folder, args.prediction_start_steps, episode)
                result['prediction_windows'] = prediction_index['windows']
                result['prediction_index_path'] = 'prediction-index.json'
            results.append(result)
            write_json(folder / 'result.json', result)
        except BaseException as exc:
            save_incomplete_attempt(folder, observations, transitions, states,
                {'episode': episode, 'environment_seed': args.seed + episode * 100000,
                 'policy_seed': config.seed, 'policy_action_counter_start': policy_action_start,
                 'policy_action_counter_end': int(agent.n_actions), 'track_id': env.track_id,
                 'action_readout': args.action_readout, 'checkpoint_sha256': digest,
                 'game_evaluation_profile': args.game_evaluation_profile,
                 'frozen_test_protocol_sha256': frozen_test['sha256'] if frozen_test else None},
                exc, env, action)
            raise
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
        'evaluation_source': evaluation_source, 'training_source': training_run.get('source'),
        'training_source_segments': training_run.get('training_source_segments',
            [{'start_step': 0, 'source': training_run.get('source')}]),
        'lap_successes': completed, 'episodes': n, 'lap_success_rate': proportion,
        'lap_success_wilson_95': [max(0., center-half), min(1., center+half)],
        'evaluation': results, 'training_writes': False,
        'initial_speed_mps': args.initial_speed_mps, 'random_start': False,
        'teacher_enabled': False, 'control_limits': {'steer': [-1, 1], 'signed_pedal': [-1, 1]},
        'agent_speed_cap_mps': None,
        'time_mode': 'Fixed simulator time; policy wall-time does not advance physics'}
    if args.backend == 'game':
        summary['policy_runtime'] = runtime
    if visual_adapter:
        summary.update(policy='Dreamer recurrent mean actor with a learned visual skip',
            visual_actor_variant=training_run['visual_actor_variant'],
            camera_training_updates=training_run['camera_training_updates'])
    if heldout:
        if checkpoint_digest(checkpoint_path) != digest:
            raise RuntimeError('Held-out evaluation changed its source checkpoint')
        summary.update(game_evaluation_profile=args.game_evaluation_profile, heldout_app_source=app_source,
            frozen_test_protocol_sha256=frozen_test['sha256'], checkpoint_unchanged=True,
            allowed_training_profile_differences=list(ALLOWED_VENUE_DIFFERENCES))
    write_json(outdir / 'evaluation.json', summary)
    print(json.dumps(summary, allow_nan=False), flush=True)


def main(argv=None):
    def stop(signum, frame):
        raise EvaluationStopped(f'Evaluation stopped by signal {signum}')
    old_handlers = {number: signal.signal(number, stop) for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        run_evaluation(argv)
    finally:
        for number, handler in old_handlers.items():
            signal.signal(number, handler)


if __name__ == '__main__':
    main()

"""Fixed-start closed-loop evaluation and true action-conditioned prediction export."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import elements
import embodied
import portal
from .common import parser, environment, agent_for, write_json, UPSTREAM_SHA, source_provenance
from .video import encode_video, observed_frames, prediction_frames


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


def valid_lap(info):
    return (info.get('lap_count', 0) >= 1 and info.get('lap_valid') is True
        and info.get('termination_reason') == 'lap_complete'
        and info.get('completed_checkpoints') == 16
        and info.get('mode') == 'agent' and info.get('controller_kind') == 'external_agent')


def export_predictions(agent, config, transitions, outdir):
    length, context = config.report_length, config.replay_context
    count = length + context
    if len(transitions) < count:
        return {'available': False, 'reason': f'Need {count} contiguous observations'}
    # One contiguous episode, with its actor-produced recurrent replay entries.
    # Repeated batch entries satisfy the checkpoint batch shape, not extra samples.
    sequence = {key: np.stack([row[key] for row in transitions[:count]])
                for key in transitions[0]}
    data = {key: np.repeat(value[None], config.batch_size, axis=0)
            for key, value in sequence.items()}
    data['stepid'] = np.zeros((config.batch_size, count, 20), np.uint8)
    data['consec'] = np.zeros((config.batch_size, count), np.int32)
    source = embodied.streams.Stateless(lambda: {k: v.copy() for k, v in data.items()})
    stream = iter(agent.stream(source))
    _, metrics = agent.report(agent.init_report(config.batch_size), next(stream))
    grid = metrics['openloop/image']
    encode_video(outdir / 'predicted-vs-actual.mp4',
                 prediction_frames(grid, sequence['image'].shape[1], length))
    np.savez_compressed(outdir / 'prediction-report.npz', openloop_image=grid,
                        actions=sequence['action'])
    size = sequence['image'].shape[1]
    future = grid[length // 2:length]
    actual = future[:, 2:2 + size, 2:2 + size].astype(np.float32)
    predicted = future[:, 2 + size:2 + size * 2, 2:2 + size].astype(np.float32)
    difference = predicted - actual
    horizons = sorted({1, min(5, len(future)), min(10, len(future)),
                       min(20, len(future)), len(future)})
    metadata = {'available': True, 'source': 'native Dreamer Agent.report openloop/image',
        'context_observations': context, 'observed_warmup_steps': length // 2,
        'future_steps': length - length // 2, 'decision_seconds': .04,
        'future_seconds': (length - length // 2) * .04,
        'native_image_size': list(sequence['image'].shape[1:]),
        'future_action_source': 'Recorded actions from this same evaluation episode',
        'trajectory_observation_indices': [context, context + length - 1],
        'first_predicted_observation_index': context + length // 2,
        'first_future_action_index': context + length // 2 - 1,
        'window_start_step': context, 'origin_step': context + length // 2,
        'last_observed_step': context + length // 2 - 1,
        'prediction_error': {'scale': 'uint8 decoded pixels (0..255)',
            'future_mae': float(np.abs(difference).mean()),
            'future_mse': float(np.square(difference).mean()),
            'by_horizon': [{'steps': h, 'seconds': h * .04,
                'mae': float(np.abs(difference[h - 1]).mean()),
                'mse': float(np.square(difference[h - 1]).mean())} for h in horizons]},
        'alignment': 'action[t] drives image[t] to image[t+1]; native report shifts recorded actions once',
        'conditioning': 'Observe warm-up images, then imagine using recorded future actions',
        'online_planning': False, 'interpolation_or_generated_replacement_frames': False}
    write_json(outdir / 'prediction.json', metadata)
    return metadata


def main(argv=None):
    p = parser(__doc__)
    p.add_argument('--checkpoint', required=True, help='Training run ckpt directory')
    p.add_argument('--episodes', type=int, default=3)
    p.add_argument('--predictions', action='store_true')
    p.add_argument('--no-video', action='store_true')
    args = p.parse_args(argv)
    if args.episodes <= 0:
        p.error('episodes must be positive')
    checkpoint_root = Path(args.checkpoint).resolve()
    training_run = json.loads((checkpoint_root.parent / 'run.json').read_text())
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
        try:
            while True:
                obs = env.step(action)
                started = time.perf_counter()
                carry, acts, outputs = agent.policy(carry,
                    {key: value[None] for key, value in obs.items()}, mode='eval')
                latencies.append(time.perf_counter() - started)
                transition = {**obs, **{k: v[0] for k, v in acts.items()},
                              **{k: v[0] for k, v in outputs.items()}}
                transitions.append(transition)
                states.append({'state': env.state, 'info': env.info})
                score += float(obs['reward'])
                action = {'action': acts['action'][0], 'reset': False}
                if obs['is_last']:
                    break
            images = np.stack([row['image'] for row in transitions])
            np.savez_compressed(folder / 'trajectory.npz',
                **{key: np.stack([row[key] for row in transitions]) for key in transitions[0]})
            write_json(folder / 'states.json', states)
            if not args.no_video:
                caption = f'Dreamer checkpoint | {int(agent.n_updates)} updates | {args.backend}'
                encode_video(folder / 'actual.mp4', observed_frames(images, caption))
            result = {'episode': episode, 'seed': args.seed + episode * 100000,
                'environment_seed': args.seed + episode * 100000,
                'policy_seed': config.seed, 'policy_action_counter_start': policy_action_start,
                'policy_action_counter_end': int(agent.n_actions),
                'track_id': env.info['track_id'], 'steps': len(transitions) - 1,
                'return': score, 'lap_count': env.info.get('lap_count', 0),
                'valid_lap': valid_lap(env.info), 'simulation_time_s': env.state['sim_time'],
                'terminated': bool(obs['is_terminal']), 'final_info': env.info,
                'policy_latency_ms_median': float(np.median(latencies[1:] or latencies) * 1000),
                'policy_latency_ms_p95': float(np.percentile(latencies[1:] or latencies, 95) * 1000),
                'fixed_start': True}
            if args.predictions:
                result['predictions'] = export_predictions(agent, config, transitions, folder)
            results.append(result)
            write_json(folder / 'result.json', result)
        finally:
            env.close()
    completed = sum(row['valid_lap'] for row in results)
    n = len(results)
    proportion, z = completed / n, 1.96
    center = (proportion + z*z / (2*n)) / (1 + z*z/n)
    half = z * np.sqrt(proportion * (1-proportion)/n + z*z/(4*n*n)) / (1+z*z/n)
    summary = {'policy': 'Dreamer native recurrent actor (sampled; eval does not use mean action)',
        'checkpoint_sha256': digest, 'training_updates': int(agent.n_updates),
        'checkpoint_id': checkpoint_path.name,
        'policy_rng_schedule': 'seed=policy_seed; action counter=episode_index*1000000+step_index',
        'dreamer_sha': UPSTREAM_SHA, 'backend': args.backend,
        'evaluation_source': source_provenance(), 'training_source': training_run.get('source'),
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

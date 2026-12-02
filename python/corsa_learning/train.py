"""Online Dreamer. The stock model, optimizer, replay, and recurrent actor are used."""
import json
import time
from functools import partial
from pathlib import Path
import numpy as np
import elements
import embodied
import portal
from .common import (parser, configuration, environment, agent_for, replay_for,
                     stream_for, scalar_metrics, write_json, UPSTREAM_SHA, source_provenance)


def main(argv=None):
    p = parser(__doc__)
    p.add_argument('--steps', type=int, default=100000)
    p.add_argument('--max-updates', type=int, default=0)
    p.add_argument('--envs', type=int, default=1)
    p.add_argument('--train-ratio', type=float, default=32.)
    p.add_argument('--save-every', type=float, default=300.)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--random-start', action='store_true', help='Training only: sample seeded track positions')
    args = p.parse_args(argv)
    if min(args.steps, args.envs, args.max_episode_steps) <= 0:
        p.error('steps, envs, and max-episode-steps must be positive')
    config = configuration(args)
    logdir = Path(config.logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    if (logdir / 'ckpt/latest').exists() and not args.resume:
        p.error('Existing checkpoint: choose another logdir or use --resume')
    if args.resume:
        if not (logdir / 'ckpt/latest').exists():
            p.error('Cannot resume: no saved checkpoint in this logdir')
        previous = elements.Config.load(logdir / 'config.yaml')
        protected = {'seed', 'batch_size', 'batch_length', 'report_length', 'replay_context'}
        changed = [key for key, value in previous.flat.items()
                   if (key in protected or key.startswith('agent.'))
                   and value != config.flat.get(key)]
        previous_run = json.loads((logdir / 'run.json').read_text())
        changed += [key for key in ('backend', 'size', 'tracks', 'random_start', 'initial_speed_mps')
                    if previous_run.get(key) != vars(args).get(key)]
        if changed:
            p.error('Resume would change the saved run contract: ' + ', '.join(changed[:12]))
    config.save(logdir / 'config.yaml')
    run_metadata = {**vars(args), 'dreamer_sha': UPSTREAM_SHA,
        'source': source_provenance(),
        'policy_hz': 25, 'observation': ['image', 'speed_mps', 'yaw_rate'],
        'evidence_kind': 'synthetic_update_test' if args.backend == 'mock' else 'online_dreamer'}
    portal.setup(ipv6=False)
    shape_env = environment(args)
    agent = agent_for(config, shape_env)
    shape_env.close()
    replay = replay_for(config)
    step = elements.Counter()
    checkpoint = elements.Checkpoint(logdir / 'ckpt', keep=2, step=step)
    checkpoint.agent, checkpoint.replay, checkpoint.step = agent, replay, step
    if args.resume:
        checkpoint.load()
        if int(step) > 0 and len(replay) == 0:
            raise RuntimeError('Resume found no readable replay sequences. Copy the complete '
                'learner directory, including replay/*.npz, rather than only its checkpoint.')
    else:
        initial = elements.Checkpoint(logdir / 'initial-ckpt', keep=1)
        initial.agent = agent
        initial.save()
    history = []
    environment_keys = ('backend', 'tracks', 'size', 'max_episode_steps',
                        'random_start', 'initial_speed_mps')
    if args.resume:
        history = previous_run.get('training_source_segments', [{
            'start_step': 0, 'source': previous_run.get('source'),
            'requested_stop_step': previous_run['steps'],
            'train_ratio': previous_run['train_ratio'], 'resumed': False,
            'environment': {key: previous_run.get(key) for key in environment_keys}}])
    history.append({'start_step': int(step), 'source': run_metadata['source'],
                    'requested_stop_step': args.steps,
                    'train_ratio': args.train_ratio, 'resumed': args.resume,
                    'environment': {key: vars(args)[key] for key in environment_keys}})
    run_metadata['training_source_segments'] = history
    write_json(logdir / 'run.json', run_metadata)
    driver = embodied.Driver([partial(environment, args, i) for i in range(args.envs)],
                             parallel=False)
    train_stream = iter(agent.stream(stream_for(config, replay)))
    carry = agent.init_train(config.batch_size)
    batch_steps = config.batch_size * config.batch_length
    started, last_save = time.monotonic(), time.monotonic()
    updates_at_start, steps_at_start = int(agent.n_updates), int(step)
    credit, last_metrics = 0., {}
    scores, lengths = [0.] * args.envs, [0] * args.envs
    metrics_file = (logdir / 'metrics.jsonl').open('a', buffering=1)
    def record(data):
        data['wall_seconds_since_loop_start'] = time.monotonic() - started
        data['run_start_step'] = steps_at_start
        metrics_file.write(json.dumps(data, allow_nan=False) + '\n')
    def callback(transition, worker):
        nonlocal carry, credit, last_metrics
        step.increment()
        replay.add(transition, worker)
        if int(step) % 256 == 0:
            record({'step': int(step), 'type': 'progress', 'updates': int(agent.n_updates)})
        scores[worker] += float(transition['reward'])
        lengths[worker] += not bool(transition['is_first'])
        if transition['is_last']:
            record({'step': int(step), 'type': 'episode', 'return': scores[worker],
                'length': lengths[worker], 'info': driver.envs[worker].info})
            scores[worker], lengths[worker] = 0., 0
        if len(replay) < batch_steps:
            return
        credit += args.train_ratio / batch_steps
        while credit >= 1 and (not args.max_updates or int(agent.n_updates) < args.max_updates):
            carry, outputs, metrics = agent.train(carry, next(train_stream))
            if 'replay' in outputs:
                replay.update(outputs['replay'])
            credit -= 1
            last_metrics = scalar_metrics(metrics) or last_metrics
            record({'step': int(step), 'type': 'update', 'updates': int(agent.n_updates),
                    'metrics': last_metrics})
    driver.on_step(callback)
    driver.reset(agent.init_policy)
    try:
        while int(step) < args.steps and (not args.max_updates or int(agent.n_updates) < args.max_updates):
            driver(lambda *a: agent.policy(*a, mode='train'), steps=args.envs)
            if time.monotonic() - last_save >= args.save_every:
                checkpoint.save()
                last_save = time.monotonic()
        checkpoint.save()
        duration = time.monotonic() - started
        summary = {'steps': int(step), 'updates': int(agent.n_updates),
            'new_updates': int(agent.n_updates) - updates_at_start,
            'wall_seconds': duration, 'environment_steps_per_second':
                (int(step) - steps_at_start) / duration,
            'backend': args.backend, 'model': args.model, 'last_metrics': last_metrics,
            'checkpoint': str(checkpoint.latest()), 'driving_success_claim': False}
        write_json(logdir / 'summary.json', summary)
        print(json.dumps(summary, allow_nan=False), flush=True)
    finally:
        driver.close()
        metrics_file.close()
    if int(agent.n_updates) == updates_at_start:
        raise RuntimeError('No training updates: increase steps beyond replay warm-up')


if __name__ == '__main__':
    main()

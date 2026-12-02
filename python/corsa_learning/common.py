import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
import elements
import embodied
import ruamel.yaml
from corsa_env import ROOT
from corsa_env.env import CorsaEnv

UPSTREAM_SHA = 'e01491fad6434b2245a3b8ca201dd7faedcc458c'


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--logdir', required=True)
    p.add_argument('--backend', choices=['sim', 'mock'], default='sim')
    p.add_argument('--tracks', default='oval_train_001', help='Comma-separated track IDs')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--model', choices=['debug', 'size1m', 'size12m', 'size25m'], default='size12m')
    p.add_argument('--platform', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--size', type=int, choices=[64, 128], default=64)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--batch-length', type=int)
    p.add_argument('--max-episode-steps', type=int, default=3000)
    p.add_argument('--initial-speed-mps', type=float, default=5.)
    p.add_argument('--renderer-url')
    return p


def configuration(args):
    configs = ruamel.yaml.YAML(typ='safe').load(
        (ROOT / 'vendor/dreamerv3/dreamerv3/configs.yaml').read_text())
    cfg = elements.Config(configs['defaults']).update(configs[args.model])
    debug = args.model == 'debug'
    cfg = cfg.update({
        'logdir': str(Path(args.logdir).resolve()), 'seed': args.seed,
        'task': 'corsa_drive', 'batch_size': args.batch_size or (2 if debug else 8),
        'batch_length': args.batch_length or (16 if debug else 64),
        'report_length': args.batch_length or (16 if debug else 64),
        'replay.size': 100000, 'replay.chunksize': 256,
        'jax.platform': args.platform, 'jax.prealloc': False,
        'jax.compute_dtype': 'float32' if debug or args.platform == 'cpu' else 'bfloat16',
        'jax.debug': False, 'jax.jit': True, 'logger.outputs': ['jsonl'],
        'agent.report_gradnorms': False,
    })
    return elements.Config({**cfg, 'jax': {**cfg.jax, 'profiler': False, 'precompile': False}})


def environment(args, index=0, mode='agent'):
    return CorsaEnv(seed=args.seed + index * 100000, tracks=args.tracks.split(','),
        size=args.size, max_steps=args.max_episode_steps, backend=args.backend,
        renderer_url=args.renderer_url, mode=mode,
        random_start=getattr(args, 'random_start', False),
        initial_speed_mps=args.initial_speed_mps)


def agent_for(config, env):
    from dreamerv3.agent import Agent
    return Agent(env.obs_space,
        {k: v for k, v in env.act_space.items() if k != 'reset'},
        elements.Config(**config.agent, logdir=config.logdir, seed=config.seed,
            jax=config.jax, batch_size=config.batch_size,
            batch_length=config.batch_length, replay_context=config.replay_context,
            report_length=config.report_length, replica=0, replicas=1))


def replay_for(config):
    return embodied.Replay(
        length=config.batch_length + config.replay_context,
        capacity=int(config.replay.size), directory=Path(config.logdir) / 'replay',
        chunksize=config.replay.chunksize, online=True, save_wait=True,
        seed=config.seed)


def stream_for(config, replay, mode='train'):
    return embodied.streams.Consec(
        embodied.streams.Stateless(replay.sample, config.batch_size, mode),
        length=config.batch_length if mode == 'train' else config.report_length,
        consec=1, prefix=config.replay_context, strict=True, contiguous=True)


def scalar_metrics(metrics):
    result = {}
    for key, value in metrics.items():
        array = np.asarray(value)
        if array.ndim == 0 and np.issubdtype(array.dtype, np.number):
            number = float(array)
            if not np.isfinite(number):
                raise FloatingPointError(f'Non-finite metric {key}: {number}')
            result[key] = number
    return result


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def source_provenance():
    def git(path, *args):
        result = subprocess.run(['git', '-C', str(path), *args], capture_output=True,
                                text=True, timeout=10)
        return result.stdout.strip() if result.returncode == 0 else None
    return {'project_commit': git(ROOT, 'rev-parse', 'HEAD'),
        'project_has_uncommitted_changes': bool(git(ROOT, 'status', '--porcelain')),
        'simulator_commit': git(ROOT / 'vendor/librecorsa', 'rev-parse', 'HEAD'),
        'dreamer_commit': UPSTREAM_SHA}


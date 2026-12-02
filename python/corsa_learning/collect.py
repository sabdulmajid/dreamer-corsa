"""Collect explicitly privileged demonstrations from TRAIN tracks only."""
import argparse
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from corsa_env import ROOT
from corsa_env.env import CorsaEnv
from corsa_env.reset import RESET_SEED_METHOD
from .common import source_provenance
from .reference import (PrivilegedReference, POLICY_SOURCE, CONTROLLER_PATH,
                        HELPER_SOURCE, bounded_float32)

OBSERVATION_KEYS = ('image', 'proprio', 'reward', 'is_first', 'is_last', 'is_terminal')
PERTURBED_POLICY_SOURCE = 'privileged_reference_controller_with_perturbations'
COLLECTOR_PATH = 'python/corsa_learning/collect.py'


@dataclass(frozen=True)
class SteeringPerturbation:
    amplitude: float = 0.
    steps: int = 12
    interval: int = 125
    warmup: int = 25
    seed: int = 1000

    def __post_init__(self):
        if not np.isfinite(self.amplitude) or not 0 <= self.amplitude <= 1:
            raise ValueError('Steering perturbation must be finite and between 0 and 1')
        if (min(self.steps, self.interval) < 1 or self.steps > self.interval
                or min(self.warmup, self.seed) < 0):
            raise ValueError('Pulse steps/interval must be positive with steps <= interval; warmup/seed non-negative')

    @property
    def policy_source(self):
        return PERTURBED_POLICY_SOURCE if self.amplitude else POLICY_SOURCE

    def profile(self):
        return {'enabled': bool(self.amplitude), 'amplitude': self.amplitude,
            'steps': self.steps, 'interval': self.interval, 'warmup': self.warmup,
            'schedule': 'alternating_pulses_v1',
            'starting_sign_rule': 'positive_when_seed_plus_episode_index_is_even', 'seed': self.seed}

    def apply(self, reference, observation_index, episode_index):
        action = bounded_float32(reference)
        elapsed = observation_index - self.warmup
        delta = 0.
        if self.amplitude and elapsed >= 0 and elapsed % self.interval < self.steps:
            pulse = elapsed // self.interval
            sign = 1 if (self.seed + episode_index + pulse) % 2 == 0 else -1
            delta = float(np.float32(sign * self.amplitude))
            action[0] = np.clip(action[0] + np.float32(delta), -1, 1)
        return action, delta


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def train_manifests(track_ids, root=ROOT):
    manifests = {}
    for track_id in track_ids:
        if not re.fullmatch(r'[a-z0-9_]+', track_id):
            raise ValueError(f'Invalid track ID: {track_id}')
        folder = Path(root) / 'assets/tracks' / track_id
        path = folder / 'manifest.json'
        manifest = json.loads(path.read_text())
        if manifest.get('track_id') != track_id or manifest.get('split') != 'train':
            raise ValueError(f'Collection permits TRAIN manifests only: {track_id}')
        for name in ('track_data.json', 'track.glb'):
            if sha256(folder / name) != manifest['files'][name]:
                raise ValueError(f'Track file hash differs from manifest: {track_id}/{name}')
        manifests[track_id] = {'track_id': track_id, 'track_split': 'train',
            'source_hash': manifest['source_hash'], 'manifest_sha256': sha256(path),
            'files': {name: manifest['files'][name] for name in ('track_data.json', 'track.glb')}}
    return manifests


def check_observation(env, observation_index, previous_action):
    if env.info['mode'] != 'agent' or env.info['controller_kind'] != 'external_agent':
        raise RuntimeError('Hidden simulator AI must remain disabled during collection')
    if env.info['track_split'] != 'train':
        raise RuntimeError('A non-TRAIN track reached the collector')
    if env.state['step_id'] != observation_index or env.state['tick'] != observation_index * 20:
        raise RuntimeError('Simulator step/tick mismatch during collection')
    if abs(env.state['sim_time'] - observation_index * .04) > 1e-9:
        raise RuntimeError('Simulator time mismatch during collection')
    if previous_action is not None and not np.array_equal(env.state['requested_action'], previous_action):
        raise RuntimeError('Simulator did not execute the stored float32 action')
    if env.info.get('action_clipped', False):
        raise RuntimeError('Simulator unexpectedly clipped a reference action')


def valid_reference_lap(obs, info):
    return bool(obs['is_terminal'] and info.get('lap_count') == 1
        and info.get('lap_valid') is True and info.get('termination_reason') == 'lap_complete'
        and info.get('completed_checkpoints') == 16
        and info.get('off_track_time_s') == 0 and info.get('wall_contact_time_s') == 0
        and info.get('mode') == 'agent' and info.get('controller_kind') == 'external_agent')


def collect_episode(env, reference, deadline=None, perturbation=None, episode_index=0):
    perturbation = perturbation or SteeringPerturbation()
    rows, states = [], []
    previous = None
    error = None
    obs = env.step({'action': np.zeros(2, np.float32), 'reset': True})
    while True:
        check_observation(env, len(rows), previous)
        if set(obs) != set(OBSERVATION_KEYS):
            raise RuntimeError('Unexpected observation keys in demonstration')
        stop_for_time = deadline is not None and time.monotonic() >= deadline
        action, diagnostic = np.zeros(2, np.float32), None
        reference_action, delta = None, 0.
        if not obs['is_last'] and not stop_for_time:
            reference_action, diagnostic = reference.control(env.state, env.info)
            reference_action = bounded_float32(reference_action)
            action, delta = perturbation.apply(reference_action, len(rows), episode_index)
        rows.append({**{key: np.asarray(obs[key]).copy() for key in OBSERVATION_KEYS},
                     'action': action.copy()})
        states.append({'observation_index': len(rows) - 1, 'policy_source': perturbation.policy_source,
            'state': dict(env.state), 'info': dict(env.info),
            'reference_action': None if reference_action is None else reference_action.tolist(),
            'action_perturbed': bool(delta), 'steering_perturbation': delta,
            'bc_target_valid': reference_action is not None and not bool(delta),
            'privileged_control_diagnostic': diagnostic})
        if obs['is_last'] or stop_for_time:
            break
        try:
            obs = env.step({'action': action, 'reset': False})
            previous = action
        except Exception as exc:
            # No next observation exists for the last stored row. Do not leave
            # an apparent supervised action whose resulting frame is missing.
            rows[-1]['action'] = np.zeros(2, np.float32)
            states[-1].update(reference_action=None, action_perturbed=False,
                              steering_perturbation=0., bc_target_valid=False)
            error = f'{type(exc).__name__}: {exc}'
            break
    arrays = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    complete = bool(arrays['is_last'][-1]) and error is None
    excluded = [i for i, row in enumerate(states[:-1]) if row['action_perturbed']]
    result = {'policy_source': perturbation.policy_source, 'learned_driver': False, 'privileged': True,
        'simulation_mode': 'agent', 'upstream_autopilot_enabled': False,
        'episode_complete': complete, 'steps': len(rows) - 1,
        'simulation_seconds': states[-1]['state']['sim_time'],
        'return': float(arrays['reward'].sum()), 'error': error,
        'termination_reason': (states[-1]['info'].get('termination_reason') if complete
                               else 'incomplete_runtime_error' if error else 'wall_time_cap'),
        'valid_reference_lap': complete and valid_reference_lap(rows[-1], states[-1]['info']),
        'bc_excluded_action_indices': excluded, 'bc_excluded_action_count': len(excluded),
        'final_info': states[-1]['info']}
    return arrays, states, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logdir', required=True)
    parser.add_argument('--tracks', default='oval_train_001')
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--max-episode-steps', type=int, default=3000)
    parser.add_argument('--initial-speed-mps', type=float, default=5.)
    parser.add_argument('--size', type=int, choices=[64, 128], default=64)
    parser.add_argument('--renderer-url')
    parser.add_argument('--fixed-start', action='store_true', help='Disable default randomized training starts')
    parser.add_argument('--max-wall-seconds', type=float, default=0, help='Optional collection time cap; 0 disables it')
    parser.add_argument('--steering-perturbation', type=float, default=0.,
                        help='Optional bounded steering pulse amplitude; forced actions are excluded from BC targets')
    parser.add_argument('--perturbation-steps', type=int, default=12)
    parser.add_argument('--perturbation-interval', type=int, default=125)
    parser.add_argument('--perturbation-warmup', type=int, default=25)
    args = parser.parse_args(argv)
    if args.episodes <= 0 or args.max_episode_steps <= 0 or args.seed < 0 or args.max_wall_seconds < 0:
        parser.error('episodes/steps must be positive; seed/time cap must be non-negative')
    try:
        perturbation = SteeringPerturbation(args.steering_perturbation, args.perturbation_steps,
            args.perturbation_interval, args.perturbation_warmup, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    tracks = tuple(dict.fromkeys(args.tracks.split(',')))
    manifests = train_manifests(tracks)
    outdir = Path(args.logdir).resolve()
    if outdir.exists() and any(outdir.iterdir()):
        parser.error('Dataset directory must be empty; existing attempts must not be overwritten')
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / 'episodes').mkdir(exist_ok=True)
    (outdir / 'states').mkdir(exist_ok=True)
    reference = PrivilegedReference()
    env = CorsaEnv(seed=args.seed, tracks=tracks, size=args.size,
        max_steps=args.max_episode_steps, initial_speed_mps=args.initial_speed_mps,
        renderer_url=args.renderer_url, random_start=not args.fixed_start, mode='agent')
    started = time.monotonic()
    deadline = started + args.max_wall_seconds if args.max_wall_seconds else None
    provenance = source_provenance()
    dataset = {'schema_version': 1, 'status': 'collecting',
        'policy_source': perturbation.policy_source, 'learned_driver': False, 'privileged': True,
        'profile': reference.profile, 'controller_source_path': CONTROLLER_PATH,
        'controller_sha256': reference.controller_sha256,
        'controller_helper_sha256': hashlib.sha256(HELPER_SOURCE.encode()).hexdigest(),
        'collector_source_path': COLLECTOR_PATH, 'collector_sha256': sha256(ROOT / COLLECTOR_PATH),
        'provenance': provenance, 'tracks': manifests,
        'observation_keys': list(OBSERVATION_KEYS), 'action_key': 'action',
        'alignment': 'action[t] is executed to produce observation[t+1]; final row action is zero',
        'privileged_fields': 'Only in hashed states sidecars; not in episode NPZ model inputs',
        'action_dt_seconds': .04, 'physics_ticks_per_action': 20,
        'collection': {'episodes_requested': args.episodes, 'seed': args.seed,
            'random_start': not args.fixed_start, 'initial_speed_mps': args.initial_speed_mps,
            'reset_seed_method': RESET_SEED_METHOD if not args.fixed_start else 'fixed_start_sequential_v1',
            'max_episode_steps': args.max_episode_steps, 'image_size': args.size,
            'max_wall_seconds': args.max_wall_seconds,
            'steering_perturbation': perturbation.profile()}, 'episodes': []}
    write_json(outdir / 'dataset.json', dataset)
    try:
        for episode in range(args.episodes):
            if deadline is not None and time.monotonic() >= deadline:
                break
            arrays, states, result = collect_episode(env, reference, deadline, perturbation, episode)
            file = Path('episodes') / f'episode-{episode:03d}.npz'
            states_file = Path('states') / f'episode-{episode:03d}.json'
            np.savez_compressed(outdir / file, **arrays)
            write_json(outdir / states_file, states)
            info = states[0]['info']
            entry = {'file': file.as_posix(), 'sha256': sha256(outdir / file),
                'states_file': states_file.as_posix(), 'states_sha256': sha256(outdir / states_file),
                'policy_source': perturbation.policy_source, 'track_id': info['track_id'], 'track_split': 'train',
                'collection_episode_index': episode,
                'bc_excluded_action_indices': result['bc_excluded_action_indices'],
                'bc_excluded_action_count': result['bc_excluded_action_count'],
                'steps': result['steps'], 'valid_reference_lap': result['valid_reference_lap'],
                'result': result, 'source_metadata': {'provenance': provenance,
                    'track': manifests[info['track_id']], 'reset_index': info['reset_index'],
                    'reset_seed': info['reset_seed'], 'reset_seed_method': info['reset_seed_method']}}
            dataset['episodes'].append(entry)
            write_json(outdir / 'dataset.json', dataset)
            print(json.dumps({'policy_source': perturbation.policy_source, 'episode': episode,
                'steps': result['steps'], 'valid_reference_lap': result['valid_reference_lap'],
                'termination_reason': result['termination_reason']}), flush=True)
            if not result['episode_complete']:
                break
        dataset['status'] = ('complete' if len(dataset['episodes']) == args.episodes
                             and all(row['result']['episode_complete'] for row in dataset['episodes'])
                             else 'incomplete')
    finally:
        try:
            env.close()
        finally:
            reference.close()
            dataset['wall_seconds'] = time.monotonic() - started
            dataset['valid_reference_laps'] = sum(row['valid_reference_lap'] for row in dataset['episodes'])
            if dataset['status'] == 'collecting':
                dataset['status'] = 'incomplete'
            write_json(outdir / 'dataset.json', dataset)
    print(json.dumps({'dataset': str(outdir / 'dataset.json'), 'status': dataset['status'],
        'policy_source': perturbation.policy_source, 'valid_reference_laps': dataset['valid_reference_laps']}), flush=True)


if __name__ == '__main__':
    main()

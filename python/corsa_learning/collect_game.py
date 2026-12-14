"""Collect labelled native-planner demonstrations from the actual RISE game only."""
import argparse
import copy
import hashlib
import json
import signal
import time
from pathlib import Path
import numpy as np
from corsa_env import ROOT
from corsa_env.game import GameEnv, GAME_ENVIRONMENT, GAME_TRACK
from corsa_env.game_lap import valid_native_lap
from corsa_env.game_profiles import TRAIN_APP_COMMIT as APP_COMMIT
from .collect import OBSERVATION_KEYS, SteeringPerturbation, sha256, write_json
from .common import source_provenance

REFERENCE_SOURCE = 'actual_game_native_planner_reference'
RECOVERY_SOURCE = REFERENCE_SOURCE + '_with_perturbations'
COLLECTOR_PATH = 'python/corsa_learning/collect_game.py'
CONTROLLER_PATH = 'src/lib/sim/f12026-car/F12026CarSim.ts'
BRIDGE_PATH = 'src/lib/research/bridge.ts'
# These are the original TRAIN assets and native code at APP_COMMIT. Files are
# hashed in place; this collector does not copy game assets into the dataset.
PINNED_FILES = {
    BRIDGE_PATH: '560ec26b025056dadd80a5dbe0a2810ce34a64149a53b063f58a4ce29f1d80f2',
    'src/lib/drive-session.ts': 'f504a31376d9005652c08f2c50d13f4a94abc4fad94767c95bfec5cbe95f630b',
    'src/lib/render/physical-sky.ts': 'a61dc36c3daf3c90e219fb9d1587ee36c40a713b6b9ad760adcadf561c48f16b',
    CONTROLLER_PATH: 'fb3ca214c112a8947fc472a817e0240cbeadcf03c413d7c8a7a7111817436b14',
    'src/lib/sim/f12026-car/VehiclePhysics.ts': 'c1e0c46657ac92009e9f3a40703cb84402a9f9b5296684f7c72c77356adcb9c5',
    'public/cars/f12026/model/f12026.glb': '573d77d7f511e5c32bf55d82c1f8b98a2d1f197349c7f4f2fecce5b78328d553',
    'public/tracks/rwanda_official_short/track_data.json': '3ca057f78bc6d5e0f217873cc8fa38e4809f932cc318c12097e7612571b9b79a',
    'public/tracks/rwanda_official/rwanda_official.glb': 'afdb3df31ce06556395d7863c6fac27b97681f8c49de2ad1136fc1c3145a7ec5',
    'public/tracks/rwanda_official/scenery/foliage.glb': '6ef5fc0193b12936d519f0faf9e3873f1027d0c218e530dfe4b50edc08fac6aa',
}


class CollectionStopped(RuntimeError):
    """A requested shutdown that must retain the active incomplete attempt."""


def stop_collection(signum, frame):
    raise CollectionStopped(f'Collection stopped by signal {signum}')


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def native_train_manifest(root=ROOT):
    for name, expected in PINNED_FILES.items():
        if sha256(Path(root) / 'vendor/librecorsa' / name) != expected:
            raise ValueError(f'Native TRAIN source differs from the pinned app: {name}')
    return {'track_id': GAME_TRACK, 'track_split': 'train', 'vehicle': 'lc26',
            'environment': GAME_ENVIRONMENT, 'app_commit': APP_COMMIT,
            'files': dict(PINNED_FILES)}


def strict_reference_lap(obs, info):
    if not bool(obs['is_last'] and obs['is_terminal']) or not valid_native_lap(info, reference=True):
        return False
    summary = info['native_lap_summary']
    return bool(info.get('lap_count') == 1
        and info['native_lap_count'] - info['native_lap_count_at_reset'] == 1
        and info.get('off_track_time_s') == 0 and info.get('wall_contact_time_s') == 0
        and info.get('native_last_lap_ms') == summary['lapTimeMs']
        and info['native_sector_times_ms'] == summary['sectorTimesMs']
        and abs(sum(summary['sectorTimesMs']) - summary['lapTimeMs']) <= 2)


def collect_episode(env, deadline=None, perturbation=None, episode_index=0, controller=None):
    """Keep every returned observation and attempted action, including failures."""
    perturbation = perturbation or SteeringPerturbation()
    policy_source = controller.policy_source if controller else (RECOVERY_SOURCE if perturbation.amplitude else REFERENCE_SOURCE)
    rows, states, error, failed_request = [], [], None, None
    started, loop_started = time.monotonic(), None
    try:
        obs = env.step({'action': np.zeros(2, np.float32), 'reset': True})
        loop_started = time.monotonic()
        while True:
            if set(obs) != set(OBSERVATION_KEYS):
                raise RuntimeError('Unexpected native model observation fields')
            index = len(rows)
            if (env.info.get('track_split') != 'train' or env.info.get('track_id') != GAME_TRACK
                    or env.info.get('mode') != 'native_reference'):
                raise RuntimeError('Only the declared native TRAIN reference is allowed')
            rows.append({**{key: np.asarray(obs[key]).copy() for key in OBSERVATION_KEYS},
                         'action': np.zeros(2, np.float32)})
            states.append({'observation_index': index, 'policy_source': policy_source,
                'state': copy.deepcopy(env.state), 'info': copy.deepcopy(env.info),
                'transition': copy.deepcopy(env.last_transition),
                'image_sha256': hashlib.sha256(obs['image'].tobytes()).hexdigest(),
                'reference_action': None, 'teacher_response': None,
                'action_perturbed': False, 'steering_perturbation': 0., 'bc_target_valid': False})
            if obs['is_last'] or (deadline is not None and time.monotonic() >= deadline):
                break
            if controller:
                reference, action, delta, teacher, forced = controller.suggestion(
                    env.state, env.info, index, episode_index)
            else:
                # Exactly one raw planner call per held 40 ms external action.
                reference = np.asarray(env.teacher_action(), np.float32)
                action, delta = perturbation.apply(reference, index, episode_index)
                teacher = copy.deepcopy(env.last_teacher_response)
                forced = bool(delta)
            failed_request = {'observation_index': index, 'reference_action': reference.tolist(),
                'attempted_action': action.tolist(), 'steering_perturbation': delta,
                'teacher_response': teacher}
            next_obs = env.step({'action': action, 'reset': False})
            # A training target exists only after its resulting frame is accepted.
            rows[-1]['action'] = action.copy()
            states[-1].update(reference_action=reference.tolist(), teacher_response=teacher,
                action_perturbed=forced, steering_perturbation=delta, bc_target_valid=not forced)
            failed_request = None
            obs = next_obs
            if controller and len(rows) % 500 == 0:
                print(json.dumps({'progress_step': len(rows), 'track_s_m': env.info.get('track_s_m'),
                    'lateral_offset_m': env.info.get('lateral_offset_m'), 'speed_mps': env.state['speed_mps'],
                    'actions_per_wall_second': len(rows) / (time.monotonic() - loop_started)}), flush=True)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        failed_request = {**(failed_request or {'observation_index': len(rows) - 1}),
            'error': error, 'last_transition': copy.deepcopy(getattr(env, 'last_transition', None)),
            'last_teacher_response': copy.deepcopy(getattr(env, 'last_teacher_response', None))}
    arrays = ({key: np.stack([row[key] for row in rows]) for key in rows[0]} if rows else {})
    complete = bool(rows and rows[-1]['is_last']) and error is None
    excluded = [i for i, row in enumerate(states[:-1]) if row['action_perturbed']]
    final_info = states[-1]['info'] if states else {}
    result = {'policy_source': policy_source, 'learned_driver': False, 'privileged': True,
        'simulation_mode': 'native_reference', 'upstream_autopilot_enabled': False,
        'episode_complete': complete, 'steps': max(0, len(rows) - 1),
        'wall_seconds': time.monotonic() - started,
        'action_loop_wall_seconds': time.monotonic() - loop_started if loop_started is not None else 0.,
        'simulation_seconds': states[-1]['state']['sim_time'] if states else 0.,
        'return': float(np.sum(arrays['reward'], dtype=np.float64)) if rows else 0.,
        'error': error, 'failed_request': failed_request,
        'termination_reason': (final_info.get('termination_reason') if complete else
                               'incomplete_runtime_error' if error else 'wall_time_cap'),
        'valid_reference_lap': bool(complete and strict_reference_lap(rows[-1], final_info)),
        'bc_excluded_action_indices': excluded, 'bc_excluded_action_count': len(excluded),
        'final_info': final_info}
    return arrays, states, result


def save_attempt(outdir, dataset, arrays, states, result, episode_index):
    """Write even a failed reset, without inventing a terminal frame."""
    outdir = Path(outdir)
    states_file = Path('states') / f'episode-{episode_index:03d}.json'
    write_json(outdir / states_file, states)
    file = Path('episodes') / f'episode-{episode_index:03d}.npz' if arrays else None
    if file:
        np.savez_compressed(outdir / file, **arrays)
    initial = states[0]['info'] if states else {}
    entry = {'file': file.as_posix() if file else None, 'sha256': sha256(outdir / file) if file else None,
        'states_file': states_file.as_posix(), 'states_sha256': sha256(outdir / states_file),
        'policy_source': dataset['policy_source'], 'track_id': GAME_TRACK, 'track_split': 'train',
        'collection_episode_index': episode_index,
        'bc_excluded_action_indices': result['bc_excluded_action_indices'],
        'bc_excluded_action_count': result['bc_excluded_action_count'],
        'steps': result['steps'], 'valid_reference_lap': result['valid_reference_lap'], 'result': result,
        'source_metadata': {'provenance': dataset['provenance'], 'track': dataset['tracks'][GAME_TRACK],
            'actual_game_profile_sha256': dataset.get('actual_game_profile_sha256'),
            **{key: initial.get(key) for key in ('reset_index', 'reset_seed', 'reset_seed_method')}}}
    dataset['episodes'].append(entry)
    write_json(outdir / 'dataset.json', dataset)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logdir', required=True)
    parser.add_argument('--game-url', default='http://127.0.0.1:3015/play?sim=main&lc26engine=rigid&track=rwanda_official_short&research=1')
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--max-episode-steps', type=int, default=9000)
    parser.add_argument('--initial-speed-mps', type=float, default=5.)
    parser.add_argument('--max-wall-seconds', type=float, default=0.)
    parser.add_argument('--steering-perturbation', type=float, default=0.)
    parser.add_argument('--perturbation-steps', type=int, default=12)
    parser.add_argument('--perturbation-interval', type=int, default=125)
    parser.add_argument('--perturbation-warmup', type=int, default=25)
    parser.add_argument('--controller', choices=('native', 'centerline'), default='native')
    parser.add_argument('--centerline-speed-mps', type=float, default=20.)
    parser.add_argument('--lateral-target-pulse-m', type=float, default=0.)
    parser.add_argument('--lateral-pulse-steps', type=int, default=100)
    parser.add_argument('--lateral-pulse-interval', type=int, default=350)
    parser.add_argument('--lateral-pulse-warmup', type=int, default=250)
    args = parser.parse_args(argv)
    if (args.episodes <= 0 or not 1 <= args.max_episode_steps <= 100000 or args.seed < 0
            or not np.isfinite(args.max_wall_seconds) or args.max_wall_seconds < 0
            or args.initial_speed_mps != 5.):
        parser.error('Use positive episode/step limits, nonnegative seed/time cap and the pinned 5 m/s start')
    try:
        controller = None
        if args.controller == 'centerline':
            from .centerline_teacher import CenterlineTeacher, CenterlineSettings
            if args.steering_perturbation:
                raise ValueError('Use centerline lateral-target pulses without additive steering pulses')
            controller = CenterlineTeacher(CenterlineSettings(target_speed_mps=args.centerline_speed_mps,
                lateral_pulse_m=args.lateral_target_pulse_m, pulse_steps=args.lateral_pulse_steps,
                pulse_interval=args.lateral_pulse_interval, pulse_warmup=args.lateral_pulse_warmup, seed=args.seed))
        elif args.lateral_target_pulse_m:
            raise ValueError('Lateral-target pulses require --controller centerline')
        perturbation = SteeringPerturbation(args.steering_perturbation, args.perturbation_steps,
            args.perturbation_interval, args.perturbation_warmup, args.seed)
        track = native_train_manifest()
        provenance = source_provenance()
        if provenance['simulator_commit'] != APP_COMMIT:
            raise ValueError('Native collection requires the pinned first-stage app commit')
    except ValueError as exc:
        parser.error(str(exc))
    outdir = Path(args.logdir).resolve()
    if outdir.exists() and any(outdir.iterdir()):
        parser.error('Dataset directory must be empty; preserve all earlier attempts')
    for folder in ('episodes', 'states'):
        (outdir / folder).mkdir(parents=True, exist_ok=True)
    policy_source = controller.policy_source if controller else (RECOVERY_SOURCE if perturbation.amplitude else REFERENCE_SOURCE)
    dataset = {'schema_version': 2, 'environment': GAME_ENVIRONMENT, 'status': 'collecting',
        'policy_source': policy_source, 'learned_driver': False, 'privileged': True,
        'profile': None, 'actual_game_profile': None, 'actual_game_profile_sha256': None,
        'controller_source_path': 'vendor/librecorsa/' + CONTROLLER_PATH,
        'controller_sha256': PINNED_FILES[CONTROLLER_PATH], 'controller_helper_sha256': PINNED_FILES[BRIDGE_PATH],
        'collector_source_path': COLLECTOR_PATH, 'collector_sha256': sha256(ROOT / COLLECTOR_PATH),
        'adapter_sha256': sha256(ROOT / 'python/corsa_env/game.py'),
        'provenance': provenance, 'tracks': {GAME_TRACK: track},
        'observation_keys': list(OBSERVATION_KEYS), 'action_key': 'action',
        'alignment': 'action[t] produces observation[t+1]; final row action is unused zero',
        'privileged_fields': 'Hashed state sidecars only; no privileged NPZ model inputs',
        'action_dt_seconds': .04, 'physics_ticks_per_action': 20, 'physics_substeps_per_action': 80,
        'collection': {'episodes_requested': args.episodes, 'seed': args.seed, 'random_start': False,
            'initial_speed_mps': args.initial_speed_mps, 'reset_seed_method': 'native_full_reset_v1',
            'seed_changes_start_state': False, 'max_episode_steps': args.max_episode_steps,
            'image_size': 64, 'max_wall_seconds': args.max_wall_seconds,
            'steering_perturbation': perturbation.profile()}, 'episodes': []}
    if controller:
        from .centerline_teacher import CONTROLLER_PATH as CENTERLINE_PATH
        dataset.update(controller_source_path=CENTERLINE_PATH, controller_sha256=sha256(ROOT / CENTERLINE_PATH),
            centerline_controller_profile=controller.profile(),
            control_authority='Python TRAIN centerline; native recommendation endpoint is never called')
    write_json(outdir / 'dataset.json', dataset)
    env = GameEnv(seed=args.seed, max_steps=args.max_episode_steps, game_url=args.game_url,
                  mode='native_reference', initial_speed_mps=args.initial_speed_mps)
    started = time.monotonic()
    deadline = started + args.max_wall_seconds if args.max_wall_seconds else None
    old_handlers = {number: signal.signal(number, stop_collection)
                    for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        for episode_index in range(args.episodes):
            if deadline is not None and time.monotonic() >= deadline:
                break
            arrays, states, result = collect_episode(env, deadline, perturbation, episode_index, controller)
            pending_stop = []
            for number in old_handlers:
                signal.signal(number, lambda signum, frame: pending_stop.append(signum))
            try:
                if states:
                    dataset['actual_game_profile'] = env.profile
                    dataset['actual_game_profile_sha256'] = canonical_hash(env.profile)
                    dataset['profile'] = states[0]['info'].get('reference_profile')
                save_attempt(outdir, dataset, arrays, states, result, episode_index)
            finally:
                for number in old_handlers:
                    signal.signal(number, stop_collection)
            print(json.dumps({'episode': episode_index, 'steps': result['steps'],
                'valid_reference_lap': result['valid_reference_lap'],
                'termination_reason': result['termination_reason']}), flush=True)
            if pending_stop or not result['episode_complete']:
                break
    finally:
        # Do not let a second scheduler signal interrupt the retained-attempt save.
        for number in old_handlers:
            signal.signal(number, signal.SIG_IGN)
        try:
            env.close()
        finally:
            dataset['wall_seconds'] = time.monotonic() - started
            dataset['status'] = ('complete' if len(dataset['episodes']) == args.episodes
                and all(ep['result']['episode_complete'] for ep in dataset['episodes']) else 'incomplete')
            write_json(outdir / 'dataset.json', dataset)
            for number, handler in old_handlers.items():
                signal.signal(number, handler)
    if dataset['status'] != 'complete':
        raise SystemExit('Collection incomplete; retained all attempts, but do not import this dataset')


if __name__ == '__main__':
    main()

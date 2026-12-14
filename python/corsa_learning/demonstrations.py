"""Validate raw demonstrations and encode replay using their executed actions."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .collect import train_manifests
from .policy import executed_action_carry

OBSERVATION_KEYS = {'image', 'proprio', 'reward', 'is_first', 'is_last', 'is_terminal'}
IMPORT_COUNTER_BASE = 2_000_000_000_000
REFERENCE_SOURCE = 'privileged_reference_controller'
RECOVERY_SOURCE = 'privileged_reference_controller_with_perturbations'


def centerline_diagnostic_matches(recorded, recomputed):
    """Allow roundoff only in recomputed float64 geometry, never controls.

    ARM and x86 NumPy differed by 2.78e-17 in curvature on a retained row.
    The bound is 1e-10 absolute plus 1e-12 relative (about 1 nm at 1 km).
    This helper is used only for the two diagnostic objects below.
    """
    if isinstance(recomputed, dict):
        return (isinstance(recorded, dict) and recorded.keys() == recomputed.keys()
                and all(centerline_diagnostic_matches(recorded[k], v) for k, v in recomputed.items()))
    if isinstance(recomputed, list):
        return (isinstance(recorded, list) and len(recorded) == len(recomputed)
                and all(centerline_diagnostic_matches(a, b) for a, b in zip(recorded, recomputed)))
    if isinstance(recomputed, (float, np.floating)):
        return (isinstance(recorded, (float, np.floating)) and np.isfinite(recorded)
                and np.isfinite(recomputed)
                and abs(recorded - recomputed) <= 1e-10 + 1e-12 * abs(recomputed))
    return type(recorded) is type(recomputed) and recorded == recomputed


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_episode(data, obs_space):
    if set(data) != OBSERVATION_KEYS | {'action'}:
        raise ValueError('Demonstration must contain only native observations and action')
    count = len(data['image'])
    if count < 2:
        raise ValueError('Demonstration has no action transition')
    for key, space in obs_space.items():
        value = data[key]
        if value.shape != (count, *space.shape) or value.dtype != space.dtype:
            raise ValueError(f'Wrong demonstration shape or dtype for {key}')
        if not np.isfinite(value).all():
            raise ValueError(f'Non-finite demonstration {key}')
    actions = data['action']
    if (actions.shape != (count, 2) or actions.dtype != np.float32
            or not np.isfinite(actions).all() or np.any(np.abs(actions) > 1)):
        raise ValueError('Expected bounded float32 demonstration actions')
    if not data['is_first'][0] or data['is_first'][1:].any():
        raise ValueError('Each demonstration file must contain exactly one episode')
    if not data['is_last'][-1] or data['is_last'][:-1].any():
        raise ValueError('Demonstration must include its final observation')
    if np.any(data['is_terminal'] & ~data['is_last']):
        raise ValueError('Terminal flag requires last flag')
    if data['reward'][0] != 0 or np.any(actions[-1] != 0):
        raise ValueError('Reset reward and unused final action must be zero')
    return count


def dataset_episodes(directory, obs_space):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'dataset.json').read_text())
    if manifest.get('schema_version') == 2:
        yield from native_dataset_episodes(directory, manifest, obs_space)
        return
    if manifest.get('schema_version') != 1 or manifest.get('policy_source') not in (REFERENCE_SOURCE, RECOVERY_SOURCE):
        raise ValueError('Expected explicitly labelled privileged reference data')
    recovery = manifest['policy_source'] == RECOVERY_SOURCE
    if recovery and not manifest.get('collection', {}).get('steering_perturbation', {}).get('enabled'):
        raise ValueError('Recovery data must declare its steering perturbation settings')
    if not manifest.get('episodes'):
        raise ValueError('Demonstration dataset is empty')
    authoritative_tracks = train_manifests(set(ep['track_id'] for ep in manifest['episodes']))
    for episode in manifest['episodes']:
        if episode.get('track_split') != 'train':
            raise ValueError('Validation or test demonstrations are forbidden')
        if not episode.get('result', {}).get('episode_complete'):
            raise ValueError('Incomplete collection attempts cannot enter replay')
        authoritative = authoritative_tracks[episode['track_id']]
        if (manifest.get('tracks', {}).get(episode['track_id']) != authoritative
                or episode.get('source_metadata', {}).get('track') != authoritative):
            raise ValueError('Demonstration track identity differs from the authoritative TRAIN manifest')
        path = (directory / episode['file']).resolve()
        if not path.is_relative_to(directory) or sha256(path) != episode['sha256']:
            raise ValueError('Demonstration path or hash is invalid')
        states_path = (directory / episode['states_file']).resolve()
        if not states_path.is_relative_to(directory) or sha256(states_path) != episode['states_sha256']:
            raise ValueError('Demonstration state sidecar path or hash is invalid')
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        count = validate_episode(data, obs_space)
        if episode['steps'] != count - 1:
            raise ValueError('Demonstration step count does not match its observations')
        states = json.loads(states_path.read_text())
        if len(states) != count:
            raise ValueError('Demonstration state count does not match observations')
        excluded = episode.get('bc_excluded_action_indices', [])
        if (not isinstance(excluded, list) or any(type(index) is not int or not 0 <= index < count - 1
                for index in excluded) or len(set(excluded)) != len(excluded)):
            raise ValueError('Invalid behavior-cloning exclusion mask')
        if excluded and not recovery:
            raise ValueError('Masked actions require a labelled recovery dataset')
        excluded = set(excluded)
        for index, row in enumerate(states):
            state, info = row['state'], row['info']
            if (row['observation_index'] != index or state['step_id'] != index
                    or state['tick'] != 20 * index
                    or abs(state['sim_time'] - .04 * index) > 1e-9):
                raise ValueError('Demonstration clock alignment is invalid')
            if (info['track_id'] != episode['track_id'] or info['track_split'] != 'train'
                    or info['mode'] != 'agent' or info['controller_kind'] != 'external_agent'):
                raise ValueError('Demonstration controller or TRAIN track identity is invalid')
            if index and not np.array_equal(state['requested_action'], data['action'][index - 1]):
                raise ValueError('Demonstration action does not produce the next observation')
            if recovery:
                perturbed, valid = index in excluded, index < count - 1 and index not in excluded
                if (row.get('action_perturbed') is not perturbed
                        or row.get('bc_target_valid') is not valid
                        or row.get('policy_source') != RECOVERY_SOURCE):
                    raise ValueError('Recovery supervision mask differs from its sidecar')
                reference = row.get('reference_action')
                if index == count - 1:
                    if reference is not None:
                        raise ValueError('Final unexecuted observation must not have a reference target')
                elif (np.asarray(reference).shape != (2,) or not np.isfinite(reference).all()
                        or np.any(np.abs(reference) > 1)):
                    raise ValueError('Invalid recovery reference action')
                elif valid and not np.array_equal(reference, data['action'][index]):
                    raise ValueError('Unforced recovery target differs from the executed action')
        yield episode, data


def native_dataset_episodes(directory, manifest, obs_space):
    """Validate the complete actual-game contract before using native targets."""
    import base64
    from corsa_env.game import GameEnv, GAME_ENVIRONMENT, GAME_TRACK
    from .collect import SteeringPerturbation
    from .collect_game import (APP_COMMIT, PINNED_FILES, CONTROLLER_PATH, BRIDGE_PATH,
        REFERENCE_SOURCE as NATIVE_REFERENCE, RECOVERY_SOURCE as NATIVE_RECOVERY,
        canonical_hash, native_train_manifest, strict_reference_lap)
    from .centerline_teacher import (CenterlineTeacher, CenterlineSettings, SOURCE as CENTERLINE_SOURCE,
        RECOVERY_SOURCE as CENTERLINE_RECOVERY, CONTROLLER_PATH as CENTERLINE_PATH)
    centerline = manifest.get('policy_source') in (CENTERLINE_SOURCE, CENTERLINE_RECOVERY)
    if (manifest.get('environment') != GAME_ENVIRONMENT
            or manifest.get('policy_source') not in (NATIVE_REFERENCE, NATIVE_RECOVERY, CENTERLINE_SOURCE, CENTERLINE_RECOVERY)
            or manifest.get('learned_driver') is not False or manifest.get('privileged') is not True
            or manifest.get('status') != 'complete' or not manifest.get('episodes')):
        raise ValueError('Expected complete, labelled actual-game reference data')
    if manifest.get('provenance', {}).get('simulator_commit') != APP_COMMIT:
        raise ValueError('Native dataset app source differs from the pinned TRAIN app')
    if (manifest.get('action_dt_seconds') != .04 or manifest.get('physics_ticks_per_action') != 20
            or manifest.get('physics_substeps_per_action') != 80):
        raise ValueError('Native dataset clock declaration differs from the app')
    track = native_train_manifest()
    if manifest.get('tracks') != {GAME_TRACK: track}:
        raise ValueError('Native collection permits the authoritative RISE TRAIN track only')
    controller = None
    if centerline:
        from corsa_env import ROOT
        profile = manifest.get('centerline_controller_profile', {})
        controller = CenterlineTeacher(CenterlineSettings(**profile.get('settings', {})))
        if (profile != controller.profile() or controller.policy_source != manifest['policy_source']
                or manifest.get('controller_source_path') != CENTERLINE_PATH
                or manifest.get('controller_sha256') != sha256(ROOT / CENTERLINE_PATH)):
            raise ValueError('Privileged TRAIN centerline controller source/profile differs')
    if ((not centerline and manifest.get('controller_sha256') != PINNED_FILES[CONTROLLER_PATH])
            or manifest.get('controller_helper_sha256') != PINNED_FILES[BRIDGE_PATH]):
        raise ValueError('Native reference controller hash differs from the pinned source')
    profile = manifest.get('actual_game_profile')
    profile_hash = canonical_hash(profile)
    if not profile or manifest.get('actual_game_profile_sha256') != profile_hash:
        raise ValueError('Native profile hash mismatch')
    settings = manifest.get('collection', {})
    if (settings.get('random_start') is not False or settings.get('image_size') != 64
            or settings.get('initial_speed_mps') != 5
            or settings.get('reset_seed_method') != 'native_full_reset_v1'
            or settings.get('seed_changes_start_state') is not False
            or settings.get('episodes_requested') != len(manifest['episodes'])):
        raise ValueError('Undeclared native reset or collection settings')
    pulse = settings.get('steering_perturbation', {})
    perturbation = SteeringPerturbation(**{key: pulse[key] for key in
        ('amplitude', 'steps', 'interval', 'warmup', 'seed')})
    if (pulse != perturbation.profile() or perturbation.seed != settings['seed']
            or (centerline and (perturbation.amplitude or controller.settings.seed != settings['seed']))
            or (not centerline and bool(perturbation.amplitude) != (manifest['policy_source'] == NATIVE_RECOVERY))):
        raise ValueError('Native recovery source and pulse schedule differ')
    for episode_index, episode in enumerate(manifest['episodes']):
        result, source = episode.get('result', {}), episode.get('source_metadata', {})
        if (episode.get('track_id') != GAME_TRACK or episode.get('track_split') != 'train'
                or episode.get('collection_episode_index') != episode_index
                or episode.get('policy_source') != manifest['policy_source']
                or source.get('track') != track or source.get('provenance') != manifest['provenance']
                or source.get('actual_game_profile_sha256') != profile_hash):
            raise ValueError('Native episode TRAIN identity or provenance mismatch')
        if result.get('episode_complete') is not True or result.get('error') is not None:
            raise ValueError('Incomplete native attempts cannot enter replay')
        if (result.get('learned_driver') is not False or result.get('privileged') is not True
                or result.get('upstream_autopilot_enabled') is not False
                or result.get('simulation_mode') != 'native_reference'
                or result.get('policy_source') != manifest['policy_source']):
            raise ValueError('Native attempt must retain its reference-only label')
        path = (directory / episode['file']).resolve()
        states_path = (directory / episode['states_file']).resolve()
        if (not path.is_relative_to(directory) or not states_path.is_relative_to(directory)
                or sha256(path) != episode['sha256'] or sha256(states_path) != episode['states_sha256']):
            raise ValueError('Native demonstration path or file hash mismatch')
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        count = validate_episode(data, obs_space)
        states = json.loads(states_path.read_text())
        if len(states) != count or episode['steps'] != count - 1 or result.get('steps') != count - 1:
            raise ValueError('Native demonstration observation/action count mismatch')
        if any(source.get(key) != states[0]['info'].get(key)
               for key in ('reset_index', 'reset_seed', 'reset_seed_method')):
            raise ValueError('Native reset metadata differs from its recorded reset')
        excluded = episode.get('bc_excluded_action_indices')
        if (not isinstance(excluded, list) or any(type(i) is not int or not 0 <= i < count - 1 for i in excluded)
                or len(excluded) != len(set(excluded))
                or episode.get('bc_excluded_action_count') != len(excluded)
                or result.get('bc_excluded_action_indices') != excluded
                or result.get('bc_excluded_action_count') != len(excluded)):
            raise ValueError('Invalid native recovery exclusion mask')
        checker = GameEnv(mode='native_reference')  # Pure validation; no browser is opened.
        for index, row in enumerate(states):
            state, info, raw = row['state'], row['info'], row['transition']
            if (row.get('observation_index') != index or row.get('policy_source') != manifest['policy_source']
                    or info.get('track_split') != 'train' or info.get('backend') != 'game'
                    or raw.get('state') != state
                    or any(info.get(key) != value for key, value in raw.get('info', {}).items())):
                raise ValueError('Native state sidecar identity mismatch')
            if (info.get('reset_seed_method') != 'native_full_reset_v1'
                    or info.get('reset_seed') != settings['seed'] + episode_index
                    or info.get('reset_index') != episode_index
                    or info.get('initial_speed_mps') != 5
                    or info.get('max_steps') != settings['max_episode_steps']
                    or info.get('reference_profile') != manifest['profile']):
                raise ValueError('Native reset or reference profile changed')
            checker.elapsed = index
            reconstructed = {**raw, 'image': {**raw['image'],
                'rgb_base64': base64.b64encode(data['image'][index].tobytes()).decode()}}
            try:
                checker._validate(reconstructed, index == 0,
                    data['action'][index - 1] if index else np.zeros(2, np.float32))
            except (RuntimeError, KeyError, TypeError) as exc:
                raise ValueError(f'Invalid native observation contract: {exc}') from exc
            if checker.profile != profile:
                raise ValueError('Native observed profile differs from the dataset profile')
            if (row.get('image_sha256') != hashlib.sha256(data['image'][index].tobytes()).hexdigest()
                    or data['reward'][index] != np.float32(0 if index == 0 else raw['reward'])
                    or bool(data['is_terminal'][index]) != (bool(raw['terminated']) and index != 0)
                    or bool(data['is_last'][index]) != bool(raw['terminated'] or raw['truncated'])
                    or not np.array_equal(data['proprio'][index],
                        np.asarray([state['speed_mps'], state['yaw_rate']], np.float32))):
                raise ValueError('Native observation differs from its raw transition')
            reference, teacher = row.get('reference_action'), row.get('teacher_response')
            if index == count - 1:
                if (reference is not None or teacher is not None or row.get('action_perturbed') is not False
                        or row.get('bc_target_valid') is not False or row.get('steering_perturbation') != 0):
                    raise ValueError('Final native observation must not have a target')
                continue
            reference = np.asarray(reference, np.float32)
            if centerline:
                expected_reference, expected_action, delta, expected_teacher, forced = controller.suggestion(
                    state, info, index, episode_index)
                diagnostics = ('diagnostic', 'centerline_diagnostic')
                teacher_matches = (isinstance(teacher, dict) and teacher.keys() == expected_teacher.keys()
                    and all(type(teacher[k]) is type(value) and teacher[k] == value
                            for k, value in expected_teacher.items() if k not in diagnostics)
                    and all(centerline_diagnostic_matches(teacher[k], expected_teacher[k]) for k in diagnostics))
                if (not np.array_equal(reference, expected_reference) or not teacher_matches
                        or not np.array_equal(data['action'][index], expected_action)
                        or row.get('steering_perturbation') != delta
                        or row.get('action_perturbed') is not forced
                        or row.get('bc_target_valid') is not (not forced)
                        or (index in excluded) != forced):
                    raise ValueError(f'Centerline executed action, teacher identity or recovery mask differs at observation {index}')
                continue
            if (reference.shape != (2,) or not np.isfinite(reference).all() or np.any(np.abs(reference) > 1)
                    or not isinstance(teacher, dict) or teacher.get('tick') != state['tick']
                    or teacher.get('advances_physics') is not False or teacher.get('privileged') is not True
                    or teacher.get('source') != 'native_autopilot_recommendation_held_40ms'
                    or not np.array_equal(np.asarray(teacher.get('action'), np.float32), reference)):
                raise ValueError('Native teacher recommendation identity mismatch')
            expected_action, delta = perturbation.apply(reference, index, episode_index)
            if (not np.array_equal(data['action'][index], expected_action)
                    or row.get('steering_perturbation') != delta
                    or row.get('action_perturbed') is not bool(delta)
                    or row.get('bc_target_valid') is not (not bool(delta))
                    or (index in excluded) != bool(delta)):
                raise ValueError('Native executed action or recovery mask differs from its schedule')
        final_obs = {key: data[key][-1] for key in obs_space}
        valid = strict_reference_lap(final_obs, states[-1]['info'])
        if (episode.get('valid_reference_lap') is not valid or result.get('valid_reference_lap') is not valid
                or result.get('final_info') != states[-1]['info']
                or result.get('simulation_seconds') != states[-1]['state']['sim_time']
                or result.get('termination_reason') != states[-1]['info']['termination_reason']
                or result.get('return') != float(np.sum(data['reward'], dtype=np.float64))):
            raise ValueError('Native result differs from its recorded game lap or transitions')
        yield episode, data


def import_replay(agent, replay, directory, max_steps=20000):
    """Import whole episodes, with fresh posterior entries under this checkpoint."""
    original_counter = int(agent.n_actions)
    imported_steps, imported_observations, episodes = 0, 0, []
    try:
        for index, (metadata, data) in enumerate(dataset_episodes(directory, agent.obs_space)):
            steps = len(data['image']) - 1
            if imported_steps + steps > max_steps:
                break
            with agent.n_actions.lock:
                agent.n_actions.value = IMPORT_COUNTER_BASE + index * 1_000_000
            carry = agent.init_policy(1)
            for time in range(len(data['image'])):
                obs = {key: data[key][time][None] for key in agent.obs_space}
                carry, discarded_action, entries = agent.policy(carry, obs, mode='eval')
                actual_action = data['action'][time][None]
                carry = executed_action_carry(carry, actual_action)
                transition = {key: value[0] for key, value in obs.items()}
                transition.update({key: value[0] for key, value in entries.items()})
                transition['action'] = actual_action[0]
                # A distinct stream prevents accidental joins between episodes.
                replay.add(transition, worker=1_000_000 + index)
            imported_steps += steps
            imported_observations += len(data['image'])
            episodes.append({key: metadata.get(key) for key in (
                'file', 'sha256', 'track_id', 'track_split', 'steps', 'valid_reference_lap')})
    finally:
        with agent.n_actions.lock:
            agent.n_actions.value = original_counter
    if not imported_steps:
        raise ValueError('No whole demonstration episode fits the import limit')
    manifest = json.loads((Path(directory) / 'dataset.json').read_text())
    return {'dataset_manifest_sha256': sha256(Path(directory) / 'dataset.json'),
        'policy_source': manifest['policy_source'],
        'imported_action_transitions': imported_steps,
        'imported_observations': imported_observations, 'episodes': episodes,
        'encoder_policy_counter_base': IMPORT_COUNTER_BASE,
        'executed_actions_condition_recurrent_state': True,
        'training_policy_counter_preserved': True,
        'controller_profile': manifest['profile'],
        'controller_source_path': manifest['controller_source_path'],
        'controller_sha256': manifest['controller_sha256'],
        'controller_helper_sha256': manifest['controller_helper_sha256'],
        'collection_provenance': manifest['provenance'],
        'collection_settings': manifest.get('collection'),
        'collector_source_path': manifest.get('collector_source_path'),
        'collector_sha256': manifest.get('collector_sha256'),
        'tracks': manifest['tracks'],
        'privileged_state_imported_into_policy': False}

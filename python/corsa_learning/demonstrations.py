"""Validate raw demonstrations and encode replay using their executed actions."""
import hashlib
import json
from pathlib import Path
import jax
import numpy as np
from .collect import train_manifests

OBSERVATION_KEYS = {'image', 'proprio', 'reward', 'is_first', 'is_last', 'is_terminal'}
IMPORT_COUNTER_BASE = 2_000_000_000_000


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


def executed_action_carry(carry, action):
    """Replace only prevact in the pinned wrapper's tree of per-batch lists.

    Agent.policy sampled an action while computing posterior entries. That
    sample is discarded for demonstration encoding. The NEXT posterior must
    condition on the demonstrated action that actually produced its image.
    """
    action = np.asarray(action, np.float32)
    previous = carry[3]
    if set(previous) != {'action'} or action.shape != (len(previous['action']), 2):
        raise ValueError('Unexpected native policy carry/action shape')
    replacement = [jax.device_put(value, template.sharding)
                   for value, template in zip(action, previous['action'])]
    return (*carry[:3], {'action': replacement})


def dataset_episodes(directory, obs_space):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'dataset.json').read_text())
    if manifest.get('schema_version') != 1 or manifest.get('policy_source') != 'privileged_reference_controller':
        raise ValueError('Expected explicitly labelled privileged reference data')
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
        'policy_source': 'privileged_reference_controller',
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
        'tracks': manifest['tracks'],
        'privileged_state_imported_into_policy': False}

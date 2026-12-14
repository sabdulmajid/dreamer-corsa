"""Validated TRAIN episodes and contiguous, optionally mirrored sequence batches."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from .common import validate_training_dataset
from .demonstrations import dataset_episodes, sha256

OBSERVATIONS = ('image', 'proprio', 'reward', 'is_first', 'is_last', 'is_terminal')


@dataclass
class Episode:
    data: dict
    imitation_mask: np.ndarray
    dataset_index: int
    episode_index: int


def load_episodes(source_run, directories, obs_space, max_steps):
    """Validate all files first. Never select only successful demonstrations."""
    if source_run.get('backend') != 'game' or source_run.get('tracks') != 'rwanda_official_short':
        raise ValueError('Sequence imitation permits actual RISE TRAIN checkpoints only')
    if set(obs_space) != set(OBSERVATIONS):
        raise ValueError('Unexpected model observation keys')
    episodes, imports, seen, total = [], [], set(), 0
    for dataset_index, directory in enumerate(directories):
        directory = Path(directory)
        manifest = validate_training_dataset(source_run, directory)
        digest = sha256(directory / 'dataset.json')
        if digest in seen:
            raise ValueError('Duplicate dataset manifest')
        seen.add(digest)
        if (manifest.get('schema_version') != 2 or
                set(manifest.get('tracks', {})) != {'rwanda_official_short'}):
            raise ValueError('Expected actual RISE TRAIN dataset')
        imported, transitions, targets = [], 0, 0
        for episode_index, (metadata, data) in enumerate(dataset_episodes(directory, obs_space)):
            if metadata['track_id'] != 'rwanda_official_short' or metadata['track_split'] != 'train':
                raise ValueError('Held-out demonstration is forbidden')
            count = len(data['image'])
            mask = ~data['is_last'].copy()
            mask[np.asarray(metadata.get('bc_excluded_action_indices', []), np.int64)] = False
            # data has only native observation arrays and executed actions.
            if set(data) != set(OBSERVATIONS) | {'action'}:
                raise ValueError('Unexpected demonstration arrays')
            episodes.append(Episode(data, mask, dataset_index, episode_index))
            transitions += count - 1
            targets += int(mask.sum())
            imported.append({key: metadata.get(key) for key in (
                'file', 'sha256', 'states_file', 'states_sha256',
                'track_id', 'track_split', 'steps', 'valid_reference_lap',
                'bc_excluded_action_indices', 'collection_episode_index')})
        if not imported or not targets:
            raise ValueError('Dataset has no complete episode with supervised actions')
        total += transitions
        imports.append({**{key: manifest.get(key) for key in (
            'policy_source', 'profile', 'actual_game_profile', 'provenance', 'tracks',
            'collection', 'collector_source_path', 'collector_sha256', 'controller_source_path',
            'controller_sha256', 'controller_helper_sha256', 'centerline_controller_profile')},
            'dataset_manifest_sha256': digest, 'episodes': imported,
            'action_transitions': transitions, 'supervised_rows': targets,
            'privileged_state_in_model_inputs': False})
    if not episodes or total > max_steps:
        raise ValueError('All whole episodes must fit the demonstration limit; no silent truncation')
    return episodes, imports


class SequenceBatches:
    """Each lane consumes a whole episode before its next shuffled episode.

    The caller carries the detached native recurrent state between chunks.
    Padding ends a lane; the next batch starts a true reset observation.
    """
    def __init__(self, episodes, batch_size, length, seed, mirror_probability=.5):
        if not episodes or min(batch_size, length) < 1 or not 0 <= mirror_probability <= 1:
            raise ValueError('Invalid sequence sampler settings')
        self.episodes, self.batch_size, self.length = episodes, batch_size, length
        self.rng = np.random.default_rng(seed)
        self.mirror_probability = mirror_probability
        self.order, self.lanes = [], [None] * batch_size

    def _start(self):
        if not self.order:
            self.order = self.rng.permutation(len(self.episodes)).tolist()
        return [self.order.pop(), 0, bool(self.rng.random() < self.mirror_probability)]

    def next(self):
        rows, trace = [], []
        for lane in range(self.batch_size):
            if self.lanes[lane] is None:
                self.lanes[lane] = self._start()
            episode_id, start, mirror = self.lanes[lane]
            episode = self.episodes[episode_id]
            end = min(start + self.length, len(episode.data['image']))
            count = end - start
            row = {key: np.zeros((self.length, *value.shape[1:]), value.dtype)
                   for key, value in episode.data.items()}
            row['is_first'][:] = True
            row['is_last'][:] = True
            for key, value in episode.data.items():
                row[key][:count] = value[start:end]
            prior = np.zeros_like(row['action'])
            if start:
                prior[:count] = episode.data['action'][start-1:end-1]
            elif count > 1:
                prior[1:count] = episode.data['action'][:end-1]
            if mirror:
                row['image'] = row['image'][:, :, ::-1].copy()
                row['proprio'][:, 1] *= -1
                row['action'][:, 0] *= -1
                prior[:, 0] *= -1
            valid, imitation = np.zeros(self.length, bool), np.zeros(self.length, bool)
            valid[:count] = True
            imitation[:count] = episode.imitation_mask[start:end]
            rows.append({**row, 'previous_action': prior, 'valid_mask': valid, 'imitation_mask': imitation})
            trace.append({'dataset_index': episode.dataset_index, 'episode_index': episode.episode_index,
                          'start_observation': start, 'observations': count, 'mirrored': mirror})
            self.lanes[lane] = None if end == len(episode.data['image']) else [episode_id, end, mirror]
        return {key: np.stack([row[key] for row in rows]) for key in rows[0]}, trace

    def state(self):
        return {'rng': self.rng.bit_generator.state, 'order': self.order, 'lanes': self.lanes}

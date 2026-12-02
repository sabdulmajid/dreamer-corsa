"""Deterministic, well-separated episode seeds and resumable reset counters."""
import json
from pathlib import Path
import numpy as np

RESET_SEED_METHOD = 'numpy_seedsequence_episode_v1'


def mixed_episode_seed(base_seed, episode_index, stream=0):
    if min(base_seed, episode_index, stream) < 0:
        raise ValueError('Seeds and episode indices must be non-negative')
    return int(np.random.SeedSequence([base_seed, episode_index, stream]).generate_state(1)[0])


class EnvResetState:
    """Checkpoint the next reset, not an unfinished physical episode."""
    def __init__(self, envs):
        self.envs = envs

    def save(self):
        return {'schema_version': 1, 'base_seeds': [env.seed for env in self.envs],
                'next_episode_indices': [env.episode + 1 for env in self.envs]}

    def load(self, data):
        indices = data['next_episode_indices']
        if (data.get('schema_version') != 1 or len(indices) != len(self.envs)
                or data['base_seeds'] != [env.seed for env in self.envs]
                or any(type(index) is not int or index < 0 for index in indices)):
            raise ValueError('Incompatible environment reset checkpoint')
        for env, index in zip(self.envs, indices):
            env.episode = index - 1


def recover_legacy_next_reset(metrics_path, saved_step, previous_run):
    """Recover a single-env legacy counter from logged episode and resume boundaries."""
    if previous_run.get('envs', 1) != 1:
        raise ValueError('Legacy multi-env run has no per-env reset counter')
    if saved_step == 0:
        return 0
    terminal_steps = set()
    for line in Path(metrics_path).read_text().splitlines():
        row = json.loads(line)
        if row.get('type') == 'episode' and row['step'] <= saved_step:
            terminal_steps.add(row['step'])
    # The first observation resets once. A completed episode resets on the NEXT
    # observation; a checkpoint at its terminal observation has not reset yet.
    count = 1 + sum(step < saved_step for step in terminal_steps)
    for segment in previous_run.get('training_source_segments', []):
        start = segment['start_step']
        if segment.get('resumed') and 0 < start < saved_step and start not in terminal_steps:
            count += 1  # Resume abandoned an unfinished physics episode.
    return count


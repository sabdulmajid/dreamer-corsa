import json
import numpy as np
from corsa_env.env import CorsaEnv
from corsa_env.reset import EnvResetState, mixed_episode_seed, recover_legacy_next_reset


def test_episode_seeds_cover_existing_simulator_sampler():
    # The unmodified simulator takes its LCG's first output as track fraction.
    # Adjacent raw seeds cover <2% here; mixed seeds must cover all quadrants.
    seeds = [mixed_episode_seed(0, episode) for episode in range(32)]
    fractions = [((1664525 * seed + 1013904223) % 2**32) / 2**32 for seed in seeds]
    assert len(set(seeds)) == 32
    assert max(fractions) - min(fractions) > .8
    assert set(int(value * 4) for value in fractions) == {0, 1, 2, 3}
    assert seeds == [mixed_episode_seed(0, episode) for episode in range(32)]


def test_reset_checkpoint_continues_seed_and_track_sequence():
    kwargs = dict(backend='mock', seed=17, random_start=True, tracks=('a', 'b', 'c'))
    original = CorsaEnv(**kwargs)
    action = {'action': [0, 0], 'reset': True}
    for _ in range(3):
        original.step(action)
    state = EnvResetState([original]).save()
    assert state['next_episode_indices'] == [3]
    original.step(action)
    expected = dict(original.info)
    resumed = CorsaEnv(**kwargs)
    EnvResetState([resumed]).load(state)
    resumed.step(action)
    for key in ('reset_index', 'reset_seed', 'reset_seed_method', 'track_id'):
        assert resumed.info[key] == expected[key]
    assert resumed.info['reset_seed'] == mixed_episode_seed(17, 3)


def test_fixed_start_seed_schedule_is_unchanged():
    env = CorsaEnv(backend='mock', seed=12)
    for index in range(3):
        env.step({'action': [0, 0], 'reset': True})
        assert env.info['reset_seed'] == 12 + index


def test_legacy_counter_recovery_handles_active_and_terminal_checkpoints(tmp_path):
    path = tmp_path / 'metrics.jsonl'
    path.write_text('\n'.join(json.dumps({'type': 'episode', 'step': step})
                              for step in [3001, 6002, 8153, 8407]))
    assert recover_legacy_next_reset(path, 10000, {'envs': 1}) == 5
    assert recover_legacy_next_reset(path, 8407, {'envs': 1}) == 4
    assert recover_legacy_next_reset(path, 0, {'envs': 1}) == 0
    history = {'envs': 1, 'training_source_segments': [{'resumed': True, 'start_step': 9000}]}
    assert recover_legacy_next_reset(path, 10000, history) == 6

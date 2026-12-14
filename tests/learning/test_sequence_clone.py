"""Sequence alignment and native gradient/checkpoint checks; no driving claim."""
import json
from types import SimpleNamespace
import jax
import numpy as np
import pytest
from corsa_learning.sequence_data import Episode, SequenceBatches, load_episodes
from corsa_learning.sequence_objective import TRAINABLE_PREFIXES, parameter_digest, sequence_functions
from corsa_learning.sequence_clone import finite_metrics, source_segments


def episode(length=9):
    rng = np.random.default_rng(31)
    data = {'image': rng.integers(0, 256, (length, 64, 64, 3), dtype=np.uint8),
        'proprio': rng.normal(size=(length, 2)).astype(np.float32),
        'reward': rng.normal(size=length).astype(np.float32),
        'action': rng.uniform(-.6, .6, (length, 2)).astype(np.float32),
        'is_first': np.arange(length) == 0, 'is_last': np.arange(length) == length-1,
        'is_terminal': np.arange(length) == length-1}
    data['action'][-1] = 0
    mask = ~data['is_last'].copy()
    mask[2] = False
    return Episode(data, mask, 0, 0)


@pytest.mark.parametrize('mirror', [0., 1.])
def test_contiguous_history_mirror_padding_and_forced_mask(mirror):
    ep = episode()
    original = {k: v.copy() for k, v in ep.data.items()}
    batches = SequenceBatches([ep], 1, 4, 7, mirror)
    first, trace = batches.next()
    second, _ = batches.next()
    last, _ = batches.next()
    reset, _ = batches.next()
    sign = -1 if mirror else 1
    np.testing.assert_array_equal(second['previous_action'][0, 0], original['action'][3] * [sign, 1])
    np.testing.assert_array_equal(first['previous_action'][0, 1:], first['action'][0, :-1])
    assert not first['imitation_mask'][0, 2]  # forced row is not an actor target
    np.testing.assert_array_equal(first['previous_action'][0, 3], first['action'][0, 2])
    assert first['is_first'][0, 0] and not second['is_first'].any()
    assert last['valid_mask'].sum() == 1 and last['imitation_mask'].sum() == 0
    assert reset['is_first'][0, 0] and trace[0]['mirrored'] == bool(mirror)
    expected = original['image'][:4, :, ::-1] if mirror else original['image'][:4]
    np.testing.assert_array_equal(first['image'][0], expected)
    np.testing.assert_array_equal(first['proprio'][0, :, 1], original['proprio'][:4, 1] * sign)
    for key in original:
        np.testing.assert_array_equal(ep.data[key], original[key])


def test_sampler_reproducible_and_does_not_add_privileged_fields():
    episodes = [episode(), episode(7)]
    a, b = SequenceBatches(episodes, 2, 4, 3), SequenceBatches(episodes, 2, 4, 3)
    for _ in range(5):
        aa, at = a.next()
        bb, bt = b.next()
        assert at == bt
        for key in aa:
            np.testing.assert_array_equal(aa[key], bb[key])
    assert set(aa) == set(episodes[0].data) | {'previous_action', 'valid_mask', 'imitation_mask'}


def test_every_dataset_hash_has_its_own_freeze_compatible_history_segment():
    imports = [{'dataset_manifest_sha256': 'a'*64}, {'dataset_manifest_sha256': 'b'*64}]
    stage = {'start_step': 50, 'stage_type': 'joint_world_model_sequence_imitation'}
    history = source_segments({'source': {'simulator_commit': 'fixture'}}, {}, imports, stage)
    assert [item['import']['dataset_manifest_sha256'] for item in history if 'import' in item] == ['a'*64, 'b'*64]
    assert history[-1] is stage


@pytest.mark.parametrize('run', [{'backend': 'sim', 'tracks': 'rwanda_official_short'},
                                {'backend': 'game', 'tracks': 'spielberg_inner'}])
def test_non_native_or_heldout_source_rejected_before_data_access(run):
    with pytest.raises(ValueError, match='actual RISE TRAIN'):
        load_episodes(run, ['missing'], {}, 100)


def test_multiple_native_datasets_validate_all_rows_and_masks(tmp_path):
    from test_game_collection import build_dataset
    from corsa_learning.collect_game import APP_COMMIT
    first, second = tmp_path / 'first', tmp_path / 'second'
    env, _, _, _, manifest = build_dataset(first, amplitude=.05)
    build_dataset(second, amplitude=0)
    run = {'backend': 'game', 'tracks': 'rwanda_official_short',
           'actual_game_profile': manifest['actual_game_profile'], 'source': {'simulator_commit': APP_COMMIT}}
    episodes, imports = load_episodes(run, [first, second], env.obs_space, 6)
    assert len(episodes) == 2 and len(imports) == 2
    assert [item['action_transitions'] for item in imports] == [3, 3]
    assert [int(ep.imitation_mask.sum()) for ep in episodes] == [1, 3]
    with pytest.raises(ValueError, match='Duplicate'):
        load_episodes(run, [first, first], env.obs_space, 6)
    with pytest.raises(ValueError, match='no silent truncation'):
        load_episodes(run, [first, second], env.obs_space, 5)


def test_native_joint_gradient_update_and_restore(tmp_path):
    """One tiny native model, two CPU updates. Inputs are labelled fixtures."""
    from corsa_learning.common import configuration, agent_for
    from corsa_env.env import CorsaEnv
    from embodied.jax import internal
    args = SimpleNamespace(model='debug', logdir=str(tmp_path), seed=19,
                           platform='cpu', batch_size=2, batch_length=4)
    config = configuration(args)
    env = CorsaEnv(backend='mock')  # shape declarations only; never stepped
    agent = agent_for(config, env)
    params = {k: v for k, v in agent.params.items() if k.startswith(TRAINABLE_PREFIXES)}
    frozen = {k: v for k, v in agent.params.items() if not k.startswith(TRAINABLE_PREFIXES)}
    frozen_hash = parameter_digest(frozen)
    old_groups = {p: parameter_digest(params, (p,)) for p in TRAINABLE_PREFIXES}
    counters = agent.save()['counters']
    put = lambda x: internal.device_put(x, agent.train_mirrored)
    batch, _ = SequenceBatches([episode()], 2, 4, 5, 1.).next()
    batch = put(batch)
    carry = agent.init_train(2)[:3]
    seed = put(np.array([19, 4], np.uint32))
    # Isolate imitation gradients to prove that action supervision reaches the
    # native image encoder and recurrent dynamics, without a cached feature.
    _, _, _, action_gradient = sequence_functions(agent.model, world_weight=0.)
    (_, (_, _)), gradients = action_gradient(params, frozen, carry, batch, seed)
    action_norms = {p: float(sum(np.square(np.asarray(jax.device_get(v))).sum()
                               for k, v in gradients.items() if k.startswith(p)) ** .5)
                    for p in ('enc/', 'dyn/', 'pol/')}
    assert all(np.isfinite(v) and v > 0 for v in action_norms.values())
    # Changing only a masked forced target cannot change this action loss.
    _, _, action_loss, _ = sequence_functions(agent.model, world_weight=0.)
    changed_actions = np.asarray(jax.device_get(batch['action'])).copy()
    changed_actions[:, 2] = .99
    changed = {**batch, 'action': put(changed_actions)}
    a, _ = action_loss(params, frozen, carry, batch, seed)
    b, _ = action_loss(params, frozen, carry, changed, seed)
    np.testing.assert_allclose(a, b, atol=0, rtol=0)
    optimizer, update, loss, _ = sequence_functions(agent.model)
    state = jax.jit(optimizer.init)(params)
    _, (_, before) = loss(params, frozen, carry, batch, seed)
    original_carry = carry
    for index in range(2):
        params, state, carry, metrics = update(params, frozen, state, carry, batch, put(np.array([19, 5+index], np.uint32)))
        assert finite_metrics(metrics)['gradient_norm'] > 0
    _, (_, after) = loss(params, frozen, original_carry, batch, seed)
    for prefix in TRAINABLE_PREFIXES:
        assert parameter_digest(params, (prefix,)) != old_groups[prefix]
    assert parameter_digest(frozen) == frozen_hash
    agent.params.update(params)
    assert agent.save()['counters'] == counters
    # The normal upstream save/load refreshes cached policy parameters.
    import elements
    checkpoint = elements.Checkpoint(tmp_path / 'checkpoint')
    checkpoint.agent = agent
    checkpoint.save()
    restored = agent_for(config, env)
    checkpoint.agent = restored
    checkpoint.load(checkpoint.latest(), keys=['agent'])
    assert parameter_digest(restored.params) == parameter_digest(agent.params)
    obs = {key: np.asarray(jax.device_get(batch[key]))[:, 0] for key in env.obs_space}
    _, actions, _ = restored.policy(restored.init_policy(2), obs, mode='eval')
    assert np.isfinite(actions['action']).all() and np.abs(actions['action']).max() <= 1
    report = {'scope': 'CPU fixture-only software check; no driving result', 'updates': 2,
        'action_only_gradient_norms': action_norms,
        'before': finite_metrics(before), 'after': finite_metrics(after),
        'all_six_trainable_groups_changed': True, 'frozen_hash_unchanged': True,
        'native_counters_unchanged': True, 'native_checkpoint_restored': True}
    (tmp_path / 'functional-check.json').write_text(json.dumps(report, indent=2)+'\n')


def test_cli_copy_fit_counts_and_source_preservation(tmp_path, monkeypatch):
    """Fixture-only end-to-end command; production dataset gates tested above."""
    import elements
    from corsa_learning import sequence_clone as command
    from corsa_learning.common import configuration, agent_for, replay_for
    from corsa_env.game import GameEnv
    from corsa_env.reset import EnvResetState
    source, outdir = tmp_path / 'source', tmp_path / 'fitted'
    source.mkdir()
    config = configuration(SimpleNamespace(model='debug', logdir=str(source), seed=19,
        platform='cpu', batch_size=1, batch_length=4))
    config.save(source / 'config.yaml')
    env = GameEnv()
    agent = agent_for(config, env)
    # Unequal counters exercise upstream load's special batch-counter behavior.
    for counter, value in ((agent.n_updates, 3), (agent.n_batches, 7), (agent.n_actions, 17)):
        with counter.lock:
            counter.value = value
    replay = replay_for(config)
    ep = episode()
    for index in range(9):
        replay.add({key: value[index] for key, value in ep.data.items()}, 0)
    checkpoint = elements.Checkpoint(source / 'ckpt')
    checkpoint.agent, checkpoint.replay = agent, replay
    checkpoint.step, checkpoint.env_resets = elements.Counter(9), EnvResetState([env])
    checkpoint.save()
    provenance = command.source_provenance()
    run = {'backend': 'game', 'tracks': 'rwanda_official_short', 'seed': 0, 'size': 64,
        'max_episode_steps': 128, 'renderer_url': None, 'initial_speed_mps': 5.,
        'source': provenance, 'behavior_cloning_updates': 11, 'joint_supervised_updates': 2,
        'fixture_only': True}
    (source / 'run.json').write_text(json.dumps(run))
    imported = {'dataset_manifest_sha256': 'f'*64, 'policy_source': 'labelled_test_fixture'}
    monkeypatch.setattr(command, 'load_episodes', lambda *_: ([ep], [imported]))
    original = command.file_hashes(source)
    command.main(['--source-run', str(source), '--dataset', 'fixture-only', '--logdir', str(outdir),
        '--platform', 'cpu', '--updates', '1', '--batch-size', '1', '--sequence-length', '4'])
    summary = json.loads((outdir / 'summary.json').read_text())
    fitted_run = json.loads((outdir / 'run.json').read_text())
    assert summary['status'] == 'complete' and not summary['driving_success_claim']
    assert summary['updates'] == 3 and summary['new_updates'] == 0
    assert summary['native_counters_preserved'] == {'updates': 3, 'batches': 7, 'actions': 17}
    assert summary['behavior_cloning_updates'] == 12 and summary['joint_supervised_updates'] == 3
    assert summary['source_files_unchanged'] and command.file_hashes(source) == original
    assert summary['replay_files_unchanged']
    assert fitted_run['training_source_segments'][-2]['import']['dataset_manifest_sha256'] == 'f'*64
    assert (outdir / 'sequence_optimizer.pkl').exists()

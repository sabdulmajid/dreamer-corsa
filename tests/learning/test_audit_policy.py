"""Read-only policy replay checks. All generated trajectories are fixtures."""
import json
from types import SimpleNamespace
import jax
import numpy as np
import pytest
from corsa_learning import audit_policy as audit
from corsa_learning.policy import PolicyReadout


def observations(count=4):
    rng = np.random.default_rng(57)
    return {'image': rng.integers(0, 255, (count, 64, 64, 3), dtype=np.uint8),
        'proprio': rng.normal(size=(count, 2)).astype(np.float32),
        'reward': np.zeros(count, np.float32), 'is_first': np.arange(count) == 0,
        'is_last': np.arange(count) == count-1, 'is_terminal': np.zeros(count, bool)}


def write_attempt(folder, data, mode='mean'):
    count = len(data['image'])
    result = {'episode': 0, 'track_id': 'rwanda_official_short', 'policy_seed': 21,
        'policy_action_counter_start': 17, 'policy_action_counter_end': 17+count,
        'action_readout': mode, 'steps': count-1}
    states = []
    for i in range(count):
        state = {'step_id': i, 'tick': i*20, 'sim_time': i*.04,
            'speed_mps': float(data['proprio'][i, 0]), 'yaw_rate': float(data['proprio'][i, 1]),
            'requested_action': np.clip(data['action'][i-1], -1, 1).tolist() if i else [0., 0.]}
        info = {'track_id': 'rwanda_official_short', 'mode': 'agent', 'controller_kind': 'external_agent',
            'native_physics_ticks': i*20, 'native_physics_time_ms': i*40,
            'physics_advances_only_on_step': True,
            **{key: False for key in ('teacher_enabled', 'teacher_recommendations_allowed',
                'native_ai_execution_enabled', 'ai_autopilot', 'human_input_enabled', 'auto_recovery_enabled')}}
        states.append({'state': state, 'info': info})
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / 'trajectory.npz', **data)
    (folder / 'result.json').write_text(json.dumps(result))
    (folder / 'states.json').write_text(json.dumps(states))
    return result, states


@pytest.mark.parametrize('recorded,current', [(None, {'kind': 'cpu'}), ({'kind': 'gpu'}, {'kind': 'cpu'})])
def test_cross_device_is_diagnostic_not_an_exact_failure(recorded, current):
    assert audit.comparison_mode('auto', recorded, current) == 'diagnostic'
    assert audit.comparison_mode('diagnostic', recorded, current) == 'diagnostic'
    with pytest.raises(ValueError, match='matching recorded'):
        audit.comparison_mode('exact', recorded, current)


def test_matched_runtime_enables_exact_comparison():
    assert audit.comparison_mode('auto', {'device': 'same'}, {'device': 'same'}) == 'exact'
    assert audit.comparison_mode('diagnostic', {'device': 'same'}, {'device': 'same'}) == 'diagnostic'


@pytest.mark.parametrize('change', ['control', 'counter', 'teacher', 'clock', 'proprio', 'track'])
def test_record_alignment_tampering_is_device_independent(tmp_path, change):
    data = observations()
    # Raw sampled proposals can exceed the actual control bounds.
    data['action'] = np.asarray([[1.4, -.8], [.2, 2.], [-.3, .4], [.1, .1]], np.float32)
    result, states = write_attempt(tmp_path, data, 'sample')
    audit.load_attempt(tmp_path)
    if change == 'control':
        states[1]['state']['requested_action'][0] = .5
    elif change == 'counter':
        result['policy_action_counter_end'] += 1
    elif change == 'teacher':
        states[1]['info']['teacher_enabled'] = True
    elif change == 'clock':
        states[1]['state']['tick'] += 1
    elif change == 'proprio':
        states[1]['state']['speed_mps'] += 1
    else:
        result['track_id'] = 'spielberg_inner'
    (tmp_path / 'result.json').write_text(json.dumps(result))
    (tmp_path / 'states.json').write_text(json.dumps(states))
    with pytest.raises(ValueError):
        audit.load_attempt(tmp_path)


def test_optional_adapter_identity_is_not_silently_ignored():
    assert audit.load_adapter({}, {}, {'action_readout': 'mean'}) is None
    from corsa_learning.visual_actor import VARIANT
    adapter = {'variant': VARIANT}
    run, evaluation = {'visual_actor_variant': VARIANT}, {'visual_actor_variant': VARIANT, 'action_readout': 'mean'}
    assert audit.load_adapter({'visual_adapter': adapter}, run, evaluation) is adapter
    with pytest.raises(ValueError):
        audit.load_adapter({'visual_adapter': adapter}, {}, {'action_readout': 'mean'})
    with pytest.raises(ValueError):
        audit.load_adapter({}, run, evaluation)
    with pytest.raises(ValueError):
        audit.load_adapter({'visual_adapter': adapter}, run, {**evaluation, 'action_readout': 'sample'})


def frozen_heldout_fixture(tmp_path):
    from corsa_env.game_profiles import TRAIN_APP_COMMIT
    declared_path = audit.ROOT / 'docs/protocols/actual-game-v2.json'
    declared = json.loads(declared_path.read_text())
    digest = 'c'*64
    data = observations()
    data['action'] = np.zeros((4, 2), np.float32)
    folder = tmp_path / 'episode-000'
    result, states = write_attempt(folder, data)
    result.update(track_id=audit.HELDOUT, policy_seed=declared['test']['policy_seed'],
        environment_seed=declared['test']['policy_seed'], policy_action_counter_start=0,
        policy_action_counter_end=4, game_evaluation_profile='spielberg_inner_test_v1',
        frozen_test_protocol_sha256='e'*64)
    for row in states:
        row['info']['track_id'] = audit.HELDOUT
    (folder / 'result.json').write_text(json.dumps(result))
    (folder / 'states.json').write_text(json.dumps(states))
    training = {'backend': 'game', 'tracks': audit.RISE,
        'source': {'simulator_commit': TRAIN_APP_COMMIT, 'project_commit': 'a'*40},
        'behavior_cloning_updates': 11, 'training_source_segments': [
            {'source': {'simulator_commit': TRAIN_APP_COMMIT}, 'import': {'dataset_manifest_sha256': 'd'*64}}]}
    selected_path = tmp_path / 'selected-rise-evaluation.json'
    selected_path.write_text(json.dumps({'checkpoint_sha256': digest, 'backend': 'game',
        'action_readout': 'mean', 'evaluation': [{'track_id': audit.RISE}]}))
    record = {'schema_version': 1, 'status': 'frozen_before_test',
        'protocol_sha256': audit.sha256(declared_path), 'checkpoint_sha256': digest,
        'checkpoint_id': 'fixture-checkpoint', 'training_project_commit': 'a'*40,
        'evaluation_project_commit': 'b'*40, 'training_dataset_manifest_sha256': ['d'*64],
        'native_dreamer_update_count': 3, 'imitation_update_count': 11,
        'selected_rise_development_result': {'track_id': audit.RISE,
            'checkpoint_sha256': digest, 'sha256': audit.sha256(selected_path)}}
    bundle = {'record': record, 'declared_protocol': declared, 'sha256': 'e'*64,
        'selected_development_artifact': {'path': selected_path.name, 'sha256': audit.sha256(selected_path)}}
    (tmp_path / 'frozen-test-protocol.json').write_text(json.dumps(bundle))
    return training, bundle, digest


def test_heldout_is_default_denied_and_partial_replay_needs_verified_freeze(tmp_path):
    training, _, digest = frozen_heldout_fixture(tmp_path)
    (tmp_path / 'episode-001').mkdir()  # Running attempt has no saved result yet.
    with pytest.raises(ValueError):
        audit.load_attempt(tmp_path / 'episode-000')
    with pytest.raises(ValueError):
        audit.evaluation_record(tmp_path, False, training)
    evaluation, folders, _, partial, pending = audit.evaluation_record(tmp_path, True, training)
    assert partial and pending == ['episode-001'] and len(folders) == 1
    attempts = [(p, *audit.load_attempt(p, audit.HELDOUT)) for p in folders]
    _, proof = audit.validate_heldout_replay(tmp_path, evaluation, training, attempts, digest)
    assert proof['expected_attempts'] == 3 and proof['only_existing_observations_replayed']
    assert evaluation['policy_runtime'] is None


@pytest.mark.parametrize('change', ['checkpoint', 'data', 'source', 'selected_bytes', 'protocol', 'seed', 'counter'])
def test_heldout_freeze_or_attempt_change_rejected_before_model_calls(tmp_path, change):
    training, bundle, digest = frozen_heldout_fixture(tmp_path)
    evaluation, folders, _, _, _ = audit.evaluation_record(tmp_path, True, training)
    attempts = [(p, *audit.load_attempt(p, audit.HELDOUT)) for p in folders]
    if change == 'checkpoint':
        digest = 'f'*64
    elif change == 'data':
        training['training_source_segments'][0]['import']['dataset_manifest_sha256'] = 'f'*64
    elif change == 'source':
        training['source']['project_commit'] = 'f'*40
    elif change == 'selected_bytes':
        (tmp_path / 'selected-rise-evaluation.json').write_text('{}')
    elif change == 'protocol':
        bundle['declared_protocol']['test']['policy_seed'] += 1
        (tmp_path / 'frozen-test-protocol.json').write_text(json.dumps(bundle))
    elif change == 'seed':
        attempts[0][1]['policy_seed'] += 1
    else:
        attempts[0][1]['policy_action_counter_start'] += 1
    with pytest.raises(ValueError):
        audit.validate_heldout_replay(tmp_path, evaluation, training, attempts, digest)


@pytest.fixture(scope='module')
def native_agent(tmp_path_factory):
    from corsa_learning.common import configuration, agent_for
    cfg = configuration(SimpleNamespace(model='debug', logdir=str(tmp_path_factory.mktemp('audit-native')),
        seed=21, platform='cpu', batch_size=1, batch_length=4))
    import elements
    shape = SimpleNamespace(obs_space=audit.observation_spaces(),
        act_space={'action': elements.Space(np.float32, (2,), -1, 1)})
    return agent_for(cfg, shape), cfg


@pytest.mark.parametrize('variant', ['mean', 'sample', 'visual'])
def test_native_recorded_replay_and_changed_action_detection(native_agent, tmp_path, variant):
    agent, config = native_agent
    adapter = None
    mode = 'mean' if variant == 'visual' else variant
    if variant == 'visual':
        from corsa_learning.visual_actor import VARIANT, camera_init
        width = agent.params['pol/mlp/linear0/kernel'].shape[0]
        adapter = {'variant': VARIANT, 'camera': camera_init(3),
            'projection': np.full((6, width), .1, np.float32)}
    policy = PolicyReadout(agent, mode, adapter)
    data = observations()
    with agent.n_actions.lock:
        agent.n_actions.value = 17
    carry = agent.init_policy(1)
    actions, entries = [], []
    for index in range(len(data['image'])):
        carry, action, output = policy(carry, {key: value[index][None] for key, value in data.items()})
        actions.append(action['action'][0])
        entries.append({key: value[0] for key, value in output.items()})
    data['action'] = np.stack(actions)
    data.update({key: np.stack([row[key] for row in entries]) for key in entries[0]})
    write_attempt(tmp_path, data, mode)
    result, stored, _, extra_calls = audit.load_attempt(tmp_path)
    actual = audit.replay_attempt(agent, policy, result, stored)
    assert actual['all_recorded_outputs_exact'] and actual['recurrent_entries_available']
    assert actual['previous_proposals_replayed_exactly'] and extra_calls == 0
    runtime = audit.policy_runtime(agent, config)
    assert audit.comparison_mode('exact', runtime, runtime) == 'exact'
    changed = {**stored, 'action': stored['action'].copy()}
    changed['action'][0, 0] += .01
    mismatch = audit.replay_attempt(agent, policy, result, changed)
    assert not mismatch['all_recorded_outputs_exact']
    assert mismatch['comparisons']['action']['first_unequal_observation'] == 0
    # The audit must feed changed recorded controls, not its newly computed action.
    assert mismatch['previous_proposals_replayed_exactly']

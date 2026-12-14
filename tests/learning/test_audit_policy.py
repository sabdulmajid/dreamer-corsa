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
            **{key: False for key in ('teacher_enabled', 'teacher_recommendations_allowed',
                'native_ai_execution_enabled', 'ai_autopilot', 'human_input_enabled')}}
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

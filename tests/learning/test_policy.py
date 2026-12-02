import hashlib
import numpy as np
import jax
from corsa_env.env import CorsaEnv
from corsa_learning.common import parser, configuration, agent_for
from corsa_learning.policy import PolicyReadout


def test_mean_readout_preserves_native_posterior_and_feeds_selected_action(tmp_path):
    args = parser('test').parse_args(['--logdir', str(tmp_path), '--backend', 'mock',
                                   '--model', 'debug', '--platform', 'cpu'])
    env = CorsaEnv(backend='mock')
    agent = agent_for(configuration(args), env)
    obs = env.step({'reset': True, 'action': [0, 0]})
    batch = {key: value[None] for key, value in obs.items()}
    def params_hash():
        digest = hashlib.sha256()
        for key, value in sorted(agent.save()['params'].items()):
            digest.update(key.encode())
            digest.update(np.asarray(value).tobytes())
        return digest.hexdigest()
    before = params_hash()
    with agent.n_actions.lock:
        agent.n_actions.value = 99
    native_carry, native_action, native_entries = agent.policy(agent.init_policy(1), batch, mode='eval')
    with agent.n_actions.lock:
        agent.n_actions.value = 99
    mean_carry, mean_action, mean_entries = PolicyReadout(agent, 'mean')(agent.init_policy(1), batch)
    for actual, expected in zip(jax.tree.leaves(mean_carry[:3]), jax.tree.leaves(native_carry[:3])):
        np.testing.assert_array_equal(actual, expected)
    for key in mean_entries:
        np.testing.assert_array_equal(mean_entries[key], native_entries[key])
    np.testing.assert_array_equal(mean_carry[3]['action'][0], mean_action['action'][0])
    assert not np.array_equal(mean_action['action'], native_action['action'])
    assert int(agent.n_actions) == 100 and int(agent.n_updates) == 0
    assert params_hash() == before


def test_sample_readout_is_an_unchanged_native_call():
    token = (object(), object(), object())
    class Agent:
        def policy(self, carry, obs, mode):
            assert carry == 'carry' and obs == 'obs' and mode == 'eval'
            return token
    assert PolicyReadout(Agent(), 'sample')('carry', 'obs') == token

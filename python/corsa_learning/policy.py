"""Explicit action readout choices for the pinned recurrent Dreamer actor."""
import jax
import ninjax as nj
import numpy as np
import embodied.jax.internal as internal


def executed_action_carry(carry, action):
    """Keep the posterior, but feed the actually executed action into the next step."""
    action = np.asarray(action, np.float32)
    previous = carry[3]
    if set(previous) != {'action'} or action.shape != (len(previous['action']), 2):
        raise ValueError('Unexpected native policy carry/action shape')
    replacement = [jax.device_put(value, template.sharding)
                   for value, template in zip(action, previous['action'])]
    return (*carry[:3], {'action': replacement})


class PolicyReadout:
    """Mean readout changes action selection, not latent posterior inference.

    Native policy() still computes the same recurrent posterior with the same
    PRNG counter. Its action sample is discarded in mean mode. This must be
    reported separately from native sampled-policy evaluation.
    """
    def __init__(self, agent, mode='sample'):
        if mode not in ('sample', 'mean'):
            raise ValueError(mode)
        self.agent, self.mode = agent, mode
        if mode == 'mean':
            if len(agent.policy_devices) != 1:
                raise ValueError('Mean readout currently supports one policy device')
            model = agent.model
            def readout(state):
                return model.pol(model.feat2tensor(state), bdims=1)['action'].pred()
            pure = nj.pure(readout)
            self.mean = jax.jit(lambda params, state: pure(
                params, state, seed=0, create=False, modify=False)[1])

    def __call__(self, carry, obs):
        carry, actions, outputs = self.agent.policy(carry, obs, mode='eval')
        if self.mode == 'mean':
            state = internal.to_global(self.agent._stack(carry)[1], self.agent.policy_sharded)
            action = np.asarray(jax.device_get(self.mean(self.agent.policy_params, state)), np.float32)
            if not np.isfinite(action).all() or action.shape != actions['action'].shape:
                raise ValueError('Invalid actor mean')
            action = np.clip(action, -1, 1)
            actions = {'action': action}
            carry = executed_action_carry(carry, action)
        return carry, actions, outputs

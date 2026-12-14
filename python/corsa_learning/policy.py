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
    def __init__(self, agent, mode='sample', visual_adapter=None):
        if mode not in ('sample', 'mean'):
            raise ValueError(mode)
        self.agent, self.mode = agent, mode
        self.visual = visual_adapter is not None
        if self.visual and mode != 'mean':
            raise ValueError('The continuous visual skip was trained for the mean actor only')
        if mode == 'mean':
            if len(agent.policy_devices) != 1:
                raise ValueError('Mean readout currently supports one policy device')
            model = agent.model
            if self.visual:
                from .visual_actor import validate_adapter, actor_input, camera
                validate_adapter(visual_adapter, agent.policy_params['pol/mlp/linear0/kernel'].shape[0])
                self.adapter = jax.device_put({k: visual_adapter[k] for k in ('camera', 'projection')})
            def readout(state, extra):
                features = model.feat2tensor(state)
                if self.visual:
                    weights, images, motion = extra
                    estimates = camera(weights['camera'], images)
                    features = actor_input(features, estimates, motion, weights['projection'])
                return model.pol(features, bdims=1)['action'].pred()
            pure = nj.pure(readout)
            self.mean = jax.jit(lambda params, state, extra=None: pure(
                params, state, extra, seed=0, create=False, modify=False)[1])

    def __call__(self, carry, obs):
        carry, actions, outputs = self.agent.policy(carry, obs, mode='eval')
        if self.mode == 'mean':
            state = internal.to_global(self.agent._stack(carry)[1], self.agent.policy_sharded)
            extra = (self.adapter, *jax.device_put((obs['image'], obs['proprio']))) if self.visual else None
            action = np.asarray(jax.device_get(self.mean(self.agent.policy_params, state, extra)), np.float32)
            if not np.isfinite(action).all() or action.shape != actions['action'].shape:
                raise ValueError('Invalid actor mean')
            action = np.clip(action, -1, 1)
            actions = {'action': action}
            carry = executed_action_carry(carry, action)
        return carry, actions, outputs

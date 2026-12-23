"""Inference with a memory study actor. Pass a freshly initialized size1m agent."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from corsa_learning.policy import PolicyReadout
from corsa_learning.portable import POLICY_KEYS
from corsa_learning.visual_actor import VARIANT, camera_init, validate_adapter


class MemoryPolicy(PolicyReadout):
    def __init__(self, agent, adapter, arm):
        super().__init__(agent, 'mean', adapter)
        self.arm = arm
        if arm == 'road':
            # Retain the driver harness, including native posterior computation.
            # The refitted road actor sees only the projected road and motion inputs.
            mean = self.mean
            self.mean = jax.jit(lambda params, state, extra:
                                 mean(params, jax.tree.map(jnp.zeros_like, state), extra))

    def __call__(self, carry, obs):
        if self.arm == 'reset':
            # RSSM._observe masks the incoming hidden state and action on reset.
            obs = {**obs, 'is_first': np.ones_like(obs['is_first'])}
        return super().__call__(carry, obs)


def load_arm(agent, path):
    """Load a locally generated, unscaled arm with the native mean-action interface."""
    path = Path(path)
    names = camera_init(0).keys()
    expected = set(agent.policy_keys) | {f'camera/{k}' for k in names} | {'projection', 'arm', 'seed'}
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(expected):
            raise ValueError('Unexpected memory study archive')
        arm, seed = str(archive['arm'].item()), int(archive['seed'].item())
        if arm not in ('road', 'reset', 'full') or path.stem != f'{arm}-{seed}':
            raise ValueError('Mismatched arm or fit seed')
        params = {k: archive[k] for k in agent.policy_keys}
        camera = {k: archive[f'camera/{k}'] for k in names}
        adapter = dict(variant=VARIANT, camera=camera, projection=archive['projection'])
    for key, value in params.items():
        if (value.shape != agent.policy_params[key].shape or value.dtype != np.float32
                or not np.isfinite(value).all()):
            raise ValueError(f'Invalid parameter {key}')
    validate_adapter(adapter, agent.policy_params['pol/mlp/linear0/kernel'].shape[0])
    agent.load(dict(params=params, counters=dict(updates=0, actions=0)), regex=POLICY_KEYS)
    return MemoryPolicy(agent, adapter, arm)

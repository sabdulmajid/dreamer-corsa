"""Causal road-feature repair during a detected camera fault.

A clean observation goes directly to the frozen policy. At the first bad image,
predict the next 32 *changes* in the camera's clean outputs from the last good
view, motion and optionally Dreamer's 512-dimensional deterministic state.
The driving policy still uses the measured speed and yaw at each decision.
"""
from pathlib import Path

import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np

from corsa_learning.policy import executed_action_carry
from corsa_learning.visual_actor import actor_input, camera
import embodied.jax.internal as internal

HORIZON = 32
WIDTH = 96
RSSM = 512
SCALE = np.array([1., 10.], np.float32)
SHAPES = {'w1': (4 + RSSM, WIDTH), 'b1': (WIDTH,), 'w2': (WIDTH, WIDTH),
          'b2': (WIDTH,), 'w3': (WIDTH, HORIZON * 2), 'b3': (HORIZON * 2,)}


def inputs(road, motion, state, memory):
    """Use only measurements at the final good frame. No clock, position or track ID."""
    speed = motion[..., 0]
    basic = jnp.stack((road[..., 0], (road[..., 1] - 30.) / 15.,
                       (speed - 50.) / 20., motion[..., 1] * 2.), -1)
    extra = state[..., :RSSM] if memory else jnp.zeros_like(state[..., :RSSM])
    extra = extra / jnp.sqrt(1e-5 + (extra ** 2).mean(-1, keepdims=True))
    return jnp.concatenate((basic, extra * .07), -1)


def predict(params, x):
    h = jax.nn.silu(x @ params['w1'] + params['b1'])
    h = jax.nn.silu(h @ params['w2'] + params['b2'])
    return (h @ params['w3'] + params['b3']).reshape(x.shape[:-1] + (HORIZON, 2))


def load_weights(path, memory):
    with np.load(Path(path), allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(f'{prefix}/{k}' for prefix in ('memory', 'anchor') for k in SHAPES):
            raise ValueError('Unexpected repair archive')
        prefix = 'memory' if memory else 'anchor'
        params = {k: archive[f'{prefix}/{k}'] for k in SHAPES}
        for k, v in params.items():
            if v.shape != SHAPES[k] or v.dtype != np.float32 or not np.isfinite(v).all():
                raise ValueError(f'Invalid repair tensor {k}')
        return jax.device_put(params)


def bounded_forecast(road, delta):
    """Keep changes within the training camera's physical operating range."""
    t = np.arange(1, HORIZON + 1, dtype=np.float32)
    limit = np.stack((.36 + .18 * t, 2. + .90 * t), -1)
    future = road + np.clip(delta * SCALE, -limit, limit)
    return np.clip(future, [-7.5, -7.], [7.5, 65.]).astype(np.float32)


class RobustPolicy:
    """One instance per sequential driver. The caller detects faults from observed RGB."""

    def __init__(self, base, weights, memory=True):
        if base.arm != 'full':
            raise ValueError('Repair requires the frozen recurrent policy')
        self.base = base
        self.agent = base.agent
        self.weights = load_weights(weights, memory)
        self.memory = memory
        self.reset()
        model = self.agent.model

        def readout(state, estimates, motion, projection):
            features = actor_input(model.feat2tensor(state), estimates, motion, projection)
            return model.pol(features, bdims=1)['action'].pred()

        pure = nj.pure(readout)
        self.mean = jax.jit(lambda params, *args: pure(
            params, *args, seed=0, create=False, modify=False)[1])

        @jax.jit
        def forecast(params, weights, image, motion, deter):
            road = camera(weights, image)
            x = inputs(road, motion, deter.astype(jnp.float32), memory)
            return road[0], predict(params, x)[0]
        self.forecast = forecast

    def reset(self):
        self.previous = None
        self.curve = None
        self.age = 0
        self.last = {}

    def state(self, carry):
        return internal.to_global(self.agent._stack(carry)[1], self.agent.policy_sharded)

    def __call__(self, carry, obs, bad):
        if obs['image'].shape != (1, 64, 64, 3):
            raise ValueError('Expected one native frame')
        if obs['is_first'][0]:
            self.reset()
        if not bad:
            self.previous = (obs['image'].copy(), obs['proprio'].copy())
            self.age = 0
            self.last = dict(bad=False, repaired=False, age=0)
            return self.base(carry, obs)

        self.age += 1
        if self.previous is not None:
            image, motion = self.previous
            if self.age == 1:
                road, delta = jax.device_get(self.forecast(
                    self.weights, self.base.adapter['camera'], *jax.device_put((image, motion)),
                    self.state(carry)['deter']))
                self.curve = bounded_forecast(road, delta)
            obs = {**obs, 'image': image}
            road = self.curve[min(self.age, HORIZON) - 1]
        else:
            # No anchor at reset. Do not infer a high speed from missing pixels.
            road = np.array([0., -7.], np.float32)
        carry, _, outputs = self.agent.policy(carry, obs, mode='eval')
        action = self.mean(self.agent.policy_params, self.state(carry),
                           *jax.device_put((road[None], obs['proprio'])), self.base.adapter['projection'])
        cmd = np.array(jax.device_get(action), dtype=np.float32, copy=True)
        if self.previous is None or self.age > HORIZON:
            cmd[0, 1] = min(0., cmd[0, 1])
        if cmd.shape != (1, 2) or not np.isfinite(cmd).all():
            raise ValueError('Invalid policy command')
        cmd = np.clip(cmd, -1., 1.)
        self.last = dict(bad=True, repaired=self.previous is not None, age=self.age,
                         target_mps=float(road[1]) + 20., bend=float(road[0]))
        return executed_action_carry(carry, cmd), {'action': cmd}, outputs

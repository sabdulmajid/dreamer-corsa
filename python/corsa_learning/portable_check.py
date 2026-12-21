"""Exercise the released RISE weights on three synthetic observations, without a game."""
import argparse
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace

import elements
import numpy as np
import portal

from .audit_policy import observation_spaces
from .common import agent_for, configuration
from .portable import load_policy


def fixture_actions(agent, path):
    policy = load_policy(agent, path)
    carry = agent.init_policy(1)
    # A gray triangle with green shoulders. No recorded images or telemetry.
    y, x = np.mgrid[:64, :64]
    image = np.full((64, 64, 3), 100, np.uint8)
    image[y < 17] = (127, 207, 255)
    image[(y >= 17) & (np.abs(x - 32) > (y - 17) * 2)] = (64, 128, 45)
    actions = []
    for step, speed in enumerate((10., 45., 20.)):
        obs = dict(image=image[None],
                   proprio=np.array([[speed, 0.]], np.float32), reward=np.zeros(1, np.float32),
                   is_first=np.array([step == 0]), is_last=np.array([False]),
                   is_terminal=np.array([False]))
        carry, action, _ = policy(carry, obs)
        actions.append(action['action'][0])
    return np.stack(actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        portal.setup(ipv6=False)
        config = configuration(SimpleNamespace(model='size1m', logdir=folder, seed=1,
                                               platform='cpu', batch_size=8, batch_length=64))
        shape = SimpleNamespace(obs_space=observation_spaces(),
            act_space={'action': elements.Space(np.float32, (2,), -1, 1)})
        actions = fixture_actions(agent_for(config, shape), args.path)
    print('Synthetic CPU check · [steering, signed pedal]', actions)
    if actions.shape != (3, 2) or not np.isfinite(actions).all() or (np.abs(actions) > 1).any():
        raise ValueError('Expected three finite steering and pedal pairs within [-1, 1]')
    # Allow for runtime differences in the categorical latent state. The model
    # must still accelerate, brake and accelerate on this exact synthetic input.
    if (np.abs(actions[:, 0]) > .25).any() or (actions[:, 1] * [1, -1, 1] < .5).any():
        raise ValueError('Unexpected CPU response to the synthetic speed changes')
    print('LC26 inference passed. No game lap was run.')


if __name__ == '__main__':
    main()

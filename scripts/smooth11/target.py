"""Exploratory RISE trials. Stabilize visual speed estimates before the actor."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import portal

from scripts.evidence.audit_game import sha256
from . import drive, check

# Fractional increase only on visibly fast sections.
GAINS = {'steady': 0., 'quick': .05, 'fast': .10}


def target(delta, last, gain):
    """Speed relative to 20 m/s. Fall quickly but attenuate small fluctuations."""
    speed = delta + 20.
    # Drop the extra demand as the camera approaches a tight corner.
    value = delta + gain * np.clip((speed - 32.) / 18., 0., 1.) * delta
    if last is None:
        return value
    # Follow steep drops in the estimate immediately.
    weight = min(1., .42 + .16 * max(0., last - value - .5))
    return last + weight * (value - last)


def install(policy, variant):
    import jax
    import ninjax as nj
    from corsa_learning.visual_actor import actor_input, camera
    model = policy.agent.model
    observe = jax.jit(camera)
    previous = None

    def readout(state, projection, estimates, motion):
        features = actor_input(model.feat2tensor(state), estimates, motion, projection)
        return model.pol(features, bdims=1)['action'].pred()

    pure = nj.pure(readout)

    @jax.jit
    def infer(params, state, projection, estimates, motion):
        return pure(params, state, projection, estimates, motion, seed=0, create=False, modify=False)[1]

    def mean(params, state, extra):
        nonlocal previous
        weights, images, motion = extra
        estimates = np.array(observe(weights['camera'], images), copy=True)
        if estimates.shape != (1, 2) or not np.isfinite(estimates).all():
            raise ValueError('Expected a single finite camera estimate')
        previous = target(float(estimates[0, 1]), previous, GAINS[variant])
        estimates[0, 1] = previous
        return infer(params, state, weights['projection'], jax.device_put(estimates), motion)

    policy.mean = mean


@contextmanager
def driver(variant):
    """Reuse the exact frozen harness and verifier in a single-trial process."""
    load, identify = drive.load_driver, drive.identity

    def make(env, args, out):
        policy, carry = load(env, args, out)
        install(policy, variant)
        return policy, carry

    def identity(weights):
        return dict(**identify(weights), target=variant, target_sha256=sha256(Path(__file__)))

    with patch.object(drive, 'identity', identity), patch.object(drive, 'load_driver', make):
        yield


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', required=True, choices=GAINS)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=Path('runs/weights/lc26-rise-v1.npz'))
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.set_defaults(arm='filtered', url=None)
    a = parser.parse_args()
    a.out = a.out / a.variant
    with driver(a.variant):
        if a.verify:
            portal.setup(ipv6=False)
            folder = a.out / f'{a.seed}-{a.arm}'
            row = check.audit(folder, a.weights, replay=True)
            if row['policy_seed'] != a.seed or row['smoke'] != a.smoke:
                raise ValueError('Wrong trial selected')
            with (folder/'verified.json').open('x') as f:
                json.dump(row, f, allow_nan=False, indent=2)
            print(a.variant, row['native_lap_ms'], row['termination_reason'], row['timed_pct'],
                  row.get('timed', {}).get('mean_abs_100ms'), row['reproduced_actions'])
        else:
            drive.trial(a)

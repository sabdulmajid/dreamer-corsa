"""Estimate pursuit curvature from three image rows on the generated circuits."""
import numpy as np


def centers(images):
    """Match a strip of asphalt between two grass strips at each depth."""
    if images.shape[1:] != (64, 64, 3) or images.dtype != np.uint8:
        raise ValueError('Expected a batch of native policy images')
    r, g, b = images[:, 20:23].astype(np.float32).transpose(3, 0, 1, 2)
    grass = np.clip((2*g-r-b)/6, 0, 1)
    integral = np.pad(grass.cumsum(axis=2), ((0,0), (0,0), (1,0)))
    # Width grows towards the camera. Scan both sides of the optical axis.
    offsets = np.arange(-14, 15)
    result = []
    for i, half in enumerate((7, 10, 13)):
        sums = integral[:, i]
        left, right = 32+offsets-half, 32+offsets+half
        shoulder = half//2
        response = (sums[:, np.minimum(64, right+shoulder)] - sums[:, right] +
                    sums[:, left] - sums[:, np.maximum(0, left-shoulder)] -
                    1.5 * (sums[:, right]-sums[:, left]))
        # Approximate the best subpixel match symmetrically.
        weight = np.exp(2.0*(response-response.max(axis=1,keepdims=True)))
        result.append((weight*offsets).sum(axis=1) / weight.sum(axis=1))
    return np.stack(result, axis=1)


def estimate(images, calibration):
    curve = centers(images) @ calibration['gains']
    speed = np.clip(calibration['cruise'] - 4*np.abs(curve), 21., 32.)
    return np.stack([np.clip(curve, -2.6, 2.6), speed-20], axis=1).astype(np.float32)


def apply_calibration(policy, calibration):
    """Only replace the existing image-to-two-floats function."""
    import jax
    import ninjax as nj
    from corsa_learning.visual_actor import actor_input
    model = policy.agent.model

    def readout(state, projection, estimates, motion):
        features = actor_input(model.feat2tensor(state), estimates, motion, projection)
        return model.pol(features, bdims=1)['action'].pred()

    pure = nj.pure(readout)

    @jax.jit
    def infer(params, state, projection, estimates, motion):
        return pure(params, state, projection, estimates, motion, seed=0, create=False, modify=False)[1]

    def mean(params, state, extra):
        weights, images, motion = extra
        estimates = estimate(np.asarray(jax.device_get(images)), calibration)
        return infer(params, state, weights['projection'], jax.device_put(estimates), motion)

    policy.mean = mean

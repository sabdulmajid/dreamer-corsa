import numpy as np
import pytest
import jax

from corsa_learning.visual_actor import (VARIANT, actor_input, camera, camera_init,
                                         validate_adapter)


def run(fn, *args):
    """Use the same explicit transfers as the deployed agent."""
    return jax.device_get(jax.jit(fn)(*jax.device_put(args)))


def test_camera_symmetry_and_no_extra_channels():
    params = camera_init(1)
    image = np.random.default_rng(12).integers(256, size=(3, 64, 64, 3), dtype=np.uint8)
    original = run(camera, params, image)
    flipped = run(camera, params, image[:, :, ::-1])
    np.testing.assert_allclose(original, flipped * [-1., 1.], atol=1e-6)
    image[:, 36:] = 0
    np.testing.assert_array_equal(run(camera, params, image), original)
    with pytest.raises(ValueError):
        camera(params, image[..., :2])


def test_actor_fuses_posterior_and_continuous_inputs():
    rng = np.random.default_rng(34)
    projection = rng.normal(size=(6, 16)).astype(np.float32)
    camera_estimate = np.array([[-2., -3.]], np.float32)
    motion = np.array([[19., -.2]], np.float32)
    posterior = rng.normal(size=(1, 16)).astype(np.float32)
    base = run(actor_input, posterior, camera_estimate, motion, projection)
    assert not np.allclose(base, run(actor_input, -posterior, camera_estimate, motion, projection))
    assert not np.allclose(base, run(actor_input, posterior, -camera_estimate, motion, projection))
    assert not np.allclose(base, run(actor_input, posterior, camera_estimate, motion * .8, projection))
    stored = dict(variant=VARIANT, camera=camera_init(0), projection=projection)
    validate_adapter(stored, 16)
    with pytest.raises(ValueError, match='projection'):
        validate_adapter(stored, 17)
    projection[0, 0] = np.nan
    with pytest.raises(ValueError, match='projection'):
        validate_adapter(stored, 16)

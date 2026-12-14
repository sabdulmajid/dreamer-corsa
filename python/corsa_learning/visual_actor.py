"""Optional continuous camera features for the native recurrent Dreamer actor.

The visual branch predicts two continuous quantities from the same RGB image.
Its learned projection adds to the world model state at the actor input. Only
model.pol produces steering and pedal. No game state or teacher is available.
"""
import jax
import jax.numpy as jnp
import numpy as np

VARIANT = 'dreamerv3_actor_visual_skip_v1'


def camera_init(seed):
    rng = np.random.default_rng(seed)

    def weight(*shape):
        return (rng.normal(size=shape) * np.sqrt(2 / np.prod(shape[:-1]))).astype(np.float32)

    return dict(c0=weight(5, 5, 3, 12), c1=weight(3, 3, 12, 18), c2=weight(3, 3, 18, 24),
                w0=weight(3 * 8 * 24, 64), w1=weight(64, 16), w2=weight(16, 2) * .1)


def road_features(weights, crop):
    if crop.shape[1:] != (24, 64, 3) or crop.dtype != jnp.uint8:
        raise ValueError('Expected the camera crop from the native 64px observation')
    x = crop.astype(jnp.float32) / 127.5 - 1
    for i in range(3):
        x = jax.lax.conv_general_dilated(x, weights[f'c{i}'], (2, 2), 'SAME',
                                        dimension_numbers=('NHWC', 'HWIO', 'NHWC'))
        x = jax.nn.silu(x * jax.lax.rsqrt(1e-5 + (x * x).mean(-1, keepdims=True)))
    x = x.reshape((x.shape[0], -1))
    y = jax.nn.silu(x @ weights['w0'])
    return jax.nn.silu(y @ weights['w1']) @ weights['w2']


def camera(weights, image):
    if image.shape[1:] != (64, 64, 3):
        raise ValueError('Only the actor camera is permitted')
    crop = image[:, 12:36]
    batch = jnp.concatenate((crop, crop[:, :, ::-1]), axis=0)
    first, mirrored = jnp.split(road_features(weights, batch), 2)
    return (first + mirrored * jnp.asarray([-1., 1.])) * .5


def visual_inputs(estimated, proprio):
    # The visual representation uses rightward curvature in 0.01/m units and
    # desired speed relative to 20 m/s. Both estimates can be wrong.
    demand, speed_delta = estimated[:, 0], estimated[:, 1]
    speed, yaw = proprio[:, 0], proprio[:, 1]
    return jnp.stack([jnp.ones_like(speed), demand * .5, yaw * 2.,
                      jnp.clip(speed_delta + 20. - speed, -4., 4.),
                      speed_delta * .2, (speed - 20.) * .2], axis=-1)


def actor_input(posterior, estimated, proprio, projection):
    state = posterior.astype(jnp.float32)
    state = state * jax.lax.rsqrt(1e-5 + (state * state).mean(-1, keepdims=True))
    return state + visual_inputs(estimated, proprio) @ projection


def validate_adapter(value, size):
    if value.get('variant') != VARIANT:
        raise ValueError('Unsupported actor adapter')
    reference = camera_init(0)
    if set(value['camera']) != set(reference):
        raise ValueError('Missing camera parameters')
    for key, template in {**reference, 'projection': np.empty((6, size))}.items():
        weights = value[key] if key == 'projection' else value['camera'][key]
        if (weights.shape != template.shape or weights.dtype != np.float32
                or not np.isfinite(weights).all()):
            raise ValueError(f'Invalid actor adapter parameter {key}')

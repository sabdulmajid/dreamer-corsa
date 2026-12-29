"""A local path and speed from one camera crop. No map inputs."""
import jax
import jax.numpy as jnp
import numpy as np
from corsa_learning.visual_actor import road_features

# Outputs are normalized in the order below. Distances are in metres.
SCALE = (1., 10., 2., 3., 6., 2.)
PARITY = (-1., 1., -1., -1., -1., -1.)
SHAPES = dict(c0=(5,5,3,12), c1=(3,3,12,18), c2=(3,3,18,24),
              w0=(576,64), w1=(64,48), w2=(48,6))


def initialize(archive, seed):
    """Transfer the old camera features. Add capacity for path regression."""
    rng = np.random.default_rng(seed)
    weights = {k:archive['camera/'+k] for k in SHAPES}
    extra = rng.normal(scale=.12, size=(64,32)).astype(np.float32)
    weights['w1'] = np.concatenate([weights['w1'],extra],axis=1)
    head = np.zeros((48,6),np.float32)
    head[:16,:2] = archive['baseline/w2'] / np.float32(SCALE[:2])
    head[16:,2:] = rng.normal(scale=.025,size=(32,4))
    weights['w2'] = head
    return weights


def predict(weights, crop):
    """Average both orientations. Reflect lateral displacement, retain speed."""
    batch = jnp.concatenate([crop,crop[:,:,::-1]],axis=0)
    a,b = jnp.split(road_features(weights,batch),2)
    return (a + b*jnp.asarray(PARITY)) * .5 * jnp.asarray(SCALE)


def guidance(pred, speed):
    """Use both adjacent waypoints near a speed-dependent lookahead."""
    lead = jnp.clip(3. + .46 * speed, 8., 32.)
    a = jnp.clip((16.-lead)/8.,0.,1.)
    b = jnp.clip((lead-16.)/16.,0.,1.)
    # Approximate local pursuit curvature using the measured arc as chord.
    k = 200. * pred[:,2:5] / jnp.square(jnp.asarray([8.,16.,32.]))
    curve = a*k[:,0] + (1.-a-b)*k[:,1] + b*k[:,2]
    bend = .35*pred[:,0] + .65*curve
    return jnp.stack([bend,pred[:,1]],axis=-1)

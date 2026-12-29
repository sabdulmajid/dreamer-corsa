"""Integrate the learned local line into the existing Dreamer actor."""
from pathlib import Path

import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np

from corsa_learning.visual_actor import actor_input, camera
from .net import predict, guidance, SHAPES


def read_model(path):
    with np.load(Path(path),allow_pickle=False) as archive:
        if sorted(archive.files)!=sorted(SHAPES):
            raise ValueError('Unexpected line camera keys')
        arrays = {k:archive[k] for k in SHAPES}
    for k,value in arrays.items():
        if value.dtype!=np.float32 or value.shape!=SHAPES[k] or not np.isfinite(value).all():
            raise ValueError(f'Invalid camera parameter {k}')
    return arrays


def combine(baseline, proposed, mix):
    """The old camera may add at most 4 m/s to the path-derived speed."""
    old = jnp.stack([baseline[:,0],jnp.minimum(baseline[:,1],proposed[:,1]+4.)],axis=-1)
    return proposed * mix + old * (1. - mix)


def estimate(weights, images, motion, line, mix):
    estimates = predict(line,images[:,12:36])
    focal = guidance(estimates,motion[:,0])
    if mix==1.:
        return focal
    return combine(camera(weights,images),focal,mix)


def install(policy, path, mix):
    """Only replace the camera readout. The recurrent model and actor stay frozen."""
    if not np.isfinite(mix) or not 0 < mix <= 1:
        raise ValueError('Expected a positive camera blend up to 1')
    line = jax.device_put(read_model(path))
    model = policy.agent.model

    def readout(state, extra, line):
        weights, images, motion = extra
        proposal = estimate(weights['camera'],images,motion,line,mix)
        features = actor_input(model.feat2tensor(state),proposal,motion,weights['projection'])
        return model.pol(features,bdims=1)['action'].pred()

    pure = nj.pure(readout)

    @jax.jit
    def infer(params, state, extra, line):
        return pure(params,state,extra,line,seed=0,create=False,modify=False)[1]

    policy.mean = lambda params,state,extra: infer(params,state,extra,line)

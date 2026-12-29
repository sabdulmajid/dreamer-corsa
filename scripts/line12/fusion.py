"""Separate transfer experiment. Compare fixed edge guidance with bounded line corrections."""
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np

from corsa_learning.visual_actor import actor_input
from scripts.transfer6.camera import apply_calibration, estimate
from .net import predict, guidance
from .policy import read_model


def calibration():
    root = Path(__file__).resolve().parents[2]/'evidence'
    settings = json.loads((root/'transfer/calibration.json').read_bytes())
    pace = root/'matrix8/pace'
    settings['cruise'] = json.loads((pace/'plan.json').read_bytes())['new_cruise_mps']
    expected = json.loads((pace/'freeze.json').read_bytes())['calibration_sha256']
    if hashlib.sha256((json.dumps(settings,indent=2)+'\n').encode()).hexdigest()!=expected:
        raise ValueError('Changed road edge settings')
    return settings


def fuse(edges, local, mix):
    # Bound the residual per frame to 0.01/m of curvature and 5 m/s before mixing.
    limits = jnp.asarray([1.,5.])
    return edges + mix*jnp.clip(local-edges,-limits,limits)


def install(policy, model_path, mix):
    if mix not in (0.,.15):
        raise ValueError('Unregistered comparison')
    settings = calibration()
    if mix==0.:
        apply_calibration(policy, settings)
        return
    line = jax.device_put(read_model(model_path))
    model = policy.agent.model

    def readout(state, projection, images, motion, edges, line):
        local = guidance(predict(line,images[:,12:36]),motion[:,0])
        estimates = fuse(edges,local,mix)
        combined = actor_input(model.feat2tensor(state),estimates,motion,projection)
        return model.pol(combined,bdims=1)['action'].pred()

    pure = nj.pure(readout)

    @jax.jit
    def infer(params,state,projection,images,motion,edges,line):
        return pure(params,state,projection,images,motion,edges,line,
                    seed=0,create=False,modify=False)[1]

    def mean(params,state,extra):
        weights,images,motion = extra
        edges = estimate(np.asarray(jax.device_get(images)),settings)
        return infer(params,state,weights['projection'],images,motion,jax.device_put(edges),line)

    policy.mean = mean

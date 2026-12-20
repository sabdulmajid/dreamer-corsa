"""Trace the pinned DreamerV3 size1m world modules without training or constructing a game."""
import json

import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np

from corsa_learning.common import configuration, parser, UPSTREAM_SHA
from dreamerv3 import rssm


def world_shape(size, cfg):
    space = dict(image=elements.Space(np.uint8, (size, size, 3)),
                 proprio=elements.Space(np.float32, (2,)))
    actions = dict(action=elements.Space(np.float32, (2,), -1, 1))
    enc = rssm.Encoder(space, **cfg.enc.simple, name='enc')
    dyn = rssm.RSSM(actions, **cfg.dyn.rssm, name='dyn')
    dec = rssm.Decoder(space, **cfg.dec.simple, name='dec')

    def trace():
        reset = jnp.array([True])
        action = dict(action=jnp.zeros((1, 2)))
        obs = {k: jnp.zeros((1, *v.shape), v.dtype) for k, v in space.items()}
        _, _, tokens = enc({}, obs, reset, training=False, single=True)
        state, _, _ = dyn.observe(dyn.initial(1), tokens, action, reset, training=False, single=True)
        _, (features, _) = dyn.imagine(state, action, 1, training=False, single=True)
        _, _, outputs = dec({}, features, reset, training=False, single=True)
        return tokens, outputs['image'].pred()

    params, (tokens, reconstruction) = jax.eval_shape(
        lambda: nj.pure(trace)({}, create=True, modify=True, seed=0))
    if reconstruction.shape != (1, size, size, 3):
        raise ValueError('Unexpected image reconstruction')
    signature = {name: param.shape for name, param in params.items()}
    return signature, dict(input_width=size, token_width=tokens.shape[-1],
                parameters={k: sum(v.size for name, v in params.items() if name.startswith(k + '/'))
                            for k in ('enc', 'dyn', 'dec')})


def main():
    cfg = configuration(parser('shapes').parse_args(
        ['--logdir', '.', '--model', 'size1m', '--platform', 'cpu']))
    results = []
    reference = None
    for size in (32, 64, 96, 128):
        try:
            signature, output = world_shape(size, cfg.agent)
            if size == 64:
                reference = signature
            results.append(output)
        except AssertionError as exc:
            if size != 32 or str(exc) != '(1, 2, 2, 16)':
                raise
            results.append(dict(input_width=size, rejected_encoder_shape=str(exc)))
    # Leave the first convolution at full size and mirror this in the decoder.
    small = cfg.update({'agent.enc.simple.outer': True, 'agent.dec.simple.outer': True})
    signature, alternative = world_shape(32, small.agent)
    alternative.update(encoder_outer=True, decoder_outer=True,
                       same_world_parameter_names_and_shapes_as_64=(signature == reference))
    print(json.dumps(dict(source=UPSTREAM_SHA, model='size1m', results=results,
                          alternative_32=alternative), indent=2))


if __name__ == '__main__':
    main()

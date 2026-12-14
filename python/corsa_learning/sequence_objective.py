"""Native Dreamer world-model losses plus joint recurrent action supervision."""
import hashlib
import json
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import optax
from .sequence_data import OBSERVATIONS

TRAINABLE_PREFIXES = ('enc/', 'dyn/', 'dec/', 'rew/', 'con/', 'pol/')


def parameter_digest(params, prefixes=None, exclude=False):
    selected = {k: v for k, v in params.items()
                if prefixes is None or k.startswith(prefixes) != exclude}
    if not selected:
        raise ValueError('Empty parameter group')
    digest = hashlib.sha256()
    for name, value in sorted(jax.device_get(selected).items()):
        value = np.asarray(value)
        digest.update(json.dumps([name, str(value.dtype), value.shape]).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def weighted_mean(values, weights):
    weights = weights.astype(jnp.float32)
    return (values.astype(jnp.float32) * weights).sum() / jnp.maximum(weights.sum(), 1.)


def sequence_functions(model, world_learning_rate=1e-5, actor_learning_rate=3e-4,
                       world_weight=1., steer_weight=10., pedal_weight=1., amplitude_weight=4.,
                       brake_weight=1., slow_turn_weight=1.):
    """Use native losses/distributions without changing upstream source.

    Only native world-model losses are selected from model.loss. JAX discards
    its unused imagination/value outputs. training=False freezes normalizers;
    it does not disable differentiation or stochastic posterior sampling.
    """
    def objective(carry, batch):
        obs = {key: batch[key] for key in OBSERVATIONS}
        _, (next_carry, _, outputs, _) = model.loss(
            carry, obs, {'action': batch['previous_action']}, training=False)
        world_losses = {key: weighted_mean(outputs['losses'][key], batch['valid_mask'])
                        for key in ('dyn', 'rep', 'rew', 'con', 'image', 'proprio')}
        world = sum(value * model.scales[key] for key, value in world_losses.items())
        distribution = model.pol(model.feat2tensor(outputs['repfeat']), bdims=2)['action']
        targets = batch['action']
        weights = batch['imitation_mask'] * (1 + amplitude_weight * jnp.minimum(jnp.abs(targets[..., 0]) / .1, 1))
        weights *= jnp.where(targets[..., 1] < 0, brake_weight, 1.)
        weights *= jnp.where((obs['proprio'][..., 0] < 16.) & (jnp.abs(targets[..., 0]) >= .05), slow_turn_weight, 1.)
        mean = distribution.pred()
        nll = weighted_mean(distribution.loss(targets), weights)
        steer = weighted_mean(jnp.square(mean[..., 0] - targets[..., 0]), weights)
        pedal = weighted_mean(jnp.square(mean[..., 1] - targets[..., 1]), weights)
        imitation = nll + steer_weight * steer + pedal_weight * pedal
        loss = world_weight * world + imitation
        metrics = {'loss': loss, 'world_loss': world, 'imitation_loss': imitation, 'nll': nll,
            'steer_mse': steer, 'pedal_mse': pedal,
            'steer_mae_unweighted': weighted_mean(jnp.abs(mean[..., 0] - targets[..., 0]), batch['imitation_mask']),
            'pedal_mae_unweighted': weighted_mean(jnp.abs(mean[..., 1] - targets[..., 1]), batch['imitation_mask']),
            'mean_stddev': weighted_mean(distribution.output.stddev.mean(-1), batch['imitation_mask']),
            'observations': batch['valid_mask'].sum(), 'supervised_rows': batch['imitation_mask'].sum(),
            **{f'world/{key}': value for key, value in world_losses.items()}}
        return loss, (jax.tree.map(jax.lax.stop_gradient, next_carry), metrics)
    pure = nj.pure(objective)
    def loss(params, frozen, carry, batch, seed):
        # Pinned Ninjax scan requires modify=True for its dependency prepass.
        # Track state writes and reject any; no updated state is adopted here.
        _, result, _, modified, created = pure({**frozen, **params}, carry, batch,
            seed=seed, create=False, modify=True, track=True)
        if modified or created:
            raise RuntimeError(f'Joint objective attempted native state writes: {modified | created}')
        return result
    labels = lambda params: {key: 'actor' if key.startswith('pol/') else 'world' for key in params}
    adam = lambda rate: optax.chain(optax.clip_by_global_norm(1.), optax.adam(rate))
    optimizer = optax.multi_transform({'actor': adam(actor_learning_rate), 'world': adam(world_learning_rate)}, labels)
    gradient = jax.jit(jax.value_and_grad(loss, has_aux=True))
    @jax.jit
    def update(params, frozen, state, carry, batch, seed):
        (_, (carry, metrics)), gradients = jax.value_and_grad(loss, has_aux=True)(params, frozen, carry, batch, seed)
        changes, state = optimizer.update(gradients, state, params)
        metrics = {**metrics, 'gradient_norm': optax.global_norm(gradients),
            **{f'gradient/{prefix[:-1]}': optax.global_norm({k: v for k, v in gradients.items() if k.startswith(prefix)})
               for prefix in TRAINABLE_PREFIXES}}
        return optax.apply_updates(params, changes), state, carry, metrics
    return optimizer, update, jax.jit(loss), gradient

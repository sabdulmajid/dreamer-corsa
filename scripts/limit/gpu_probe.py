"""Measure how the RISE mean actor responds to one changed input at a time.

Run with PYTHONPATH=python. Pass a trusted learner directory and a RISE
evaluation directory. The probe reads saved posterior states and actions.
It never drives the game, queries road geometry or changes the checkpoint.
"""
import argparse
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import portal

from corsa_learning.audit_policy import load_adapter, load_attempt, observation_spaces, sha256
from corsa_learning.common import agent_for, write_json
from corsa_learning.evaluate import checkpoint_digest
from corsa_learning.visual_actor import actor_input, camera, validate_adapter


def camera_variants(image):
    """Translate by three columns, or replace rows 12 through 35 with mean RGB."""
    left = jnp.concatenate((image[:, :, 3:], jnp.repeat(image[:, :, -1:], 3, axis=2)), axis=2)
    right = jnp.concatenate((jnp.repeat(image[:, :, :1], 3, axis=2), image[:, :, :-3]), axis=2)
    fill = jnp.rint(image[:, 12:36].mean(axis=(1, 2), keepdims=True)).astype(jnp.uint8)
    blank = image.at[:, 12:36].set(fill)
    return left, right, blank


def stats(a, b):
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2 or not len(a):
        raise ValueError('Expected equally sized steering and signed pedal arrays')
    delta = np.abs(a.astype(np.float64) - b)
    if not np.isfinite(delta).all():
        raise ValueError('Nonfinite action difference')
    return dict(mean_absolute=delta.mean(0).tolist(), p95_absolute=np.quantile(delta, .95, axis=0).tolist(),
                max_absolute=delta.max(0).tolist(), fraction_above_0_01=(delta > .01).mean(0).tolist())


def assess(root, evaluation):
    root, evaluation = root.resolve(), evaluation.resolve()
    record = json.loads((evaluation / 'evaluation.json').read_bytes())
    training = json.loads((root / 'run.json').read_bytes())
    ckpt = root / 'ckpt' / (root / 'ckpt/latest').read_text().strip()
    digest = checkpoint_digest(ckpt)
    episode = evaluation / 'episode-000'
    result, data, _, _ = load_attempt(episode)
    if (record['checkpoint_sha256'] != digest or record['checkpoint_id'] != ckpt.name
            or record['backend'] != 'game' or record['training_writes'] is not False
            or record['teacher_enabled'] is not False or record['evaluation'] != [result]
            or result.get('status') == 'incomplete' or result['steps'] < 2
            or not data['is_last'][-1] or result['steps'] + 1 != len(data['image'])):
        raise ValueError('Expected one complete RISE attempt with this frozen checkpoint')
    with (ckpt / 'agent.pkl').open('rb') as file:
        saved = pickle.load(file)
    adapter = load_adapter(saved, training, record)
    if adapter is None:
        raise ValueError('The camera branch is required')

    config = elements.Config.load(root / 'config.yaml').update({
        'seed': result['policy_seed'], 'jax.platform': 'cuda',
        'jax.prealloc': False, 'jax.compute_dtype': 'float32'})
    portal.setup(ipv6=False)
    shape = SimpleNamespace(obs_space=observation_spaces(),
                            act_space={'action': elements.Space(np.float32, (2,), -1, 1)})
    agent = agent_for(config, shape)
    agent.load(saved)
    weights = {k: v for k, v in agent.params.items() if k.startswith('pol/')}
    validate_adapter(adapter, weights['pol/mlp/linear0/kernel'].shape[0])
    projection, cnn = jax.device_put((adapter['projection'], adapter['camera']))
    model = agent.model
    pure = nj.pure(lambda x: model.pol(x, bdims=1)['action'].pred().astype(jnp.float32))

    @jax.jit
    def compare(weights, projection, cnn, image, motion, posterior, displaced):
        state = model.feat2tensor(posterior)
        variants = (image, *camera_variants(image))
        obs = jnp.split(camera(cnn, jnp.concatenate(variants)), 4)

        def predict(x, vision, delta=(0., 0.)):
            inputs = actor_input(x, vision, motion + jnp.asarray(delta, jnp.float32), projection)
            return pure(weights, inputs, seed=0, create=False, modify=False)[1]

        return {'original': predict(state, obs[0]), 'shift_left': predict(state, obs[1]),
                'shift_right': predict(state, obs[2]), 'mean_rgb': predict(state, obs[3]),
                'faster': predict(state, obs[0], (2.,0.)), 'slower': predict(state, obs[0], (-2.,0.)),
                'right_yaw': predict(state, obs[0], (0.,.1)), 'left_yaw': predict(state, obs[0], (0.,-.1)),
                'other_posterior': predict(model.feat2tensor(displaced), obs[0])}

    def posterior(indices):
        return {k: data['dyn/' + k][indices] for k in ('deter', 'stoch')}

    n = result['steps']
    chunks = []
    for start in range(0, n, 128):
        ix = np.minimum(np.arange(start, start + 128), n - 1)
        batch = jax.device_put((data['image'][ix], data['proprio'][ix], posterior(ix),
                                posterior((ix + n//2) % n)))
        chunks.append(jax.device_get(compare(weights, projection, cnn, *batch)))
    pred = {k: np.concatenate([chunk[k] for chunk in chunks])[:n] for k in chunks[0]}
    original = pred.pop('original')
    error = stats(original, data['action'][:-1])
    tolerance = .01 if record['policy_runtime']['policy_devices'][0]['platform'] == 'gpu' else .0001
    if max(error['max_absolute']) > tolerance:
        raise ValueError(f'Nominal batch failed to reproduce recorded actions. {error}')
    if jax.devices()[0].platform != 'gpu' or np.min(data['proprio'][:-1,0]) < 2.:
        raise ValueError('Expected GPU and room to lower speed')
    speed_difference = pred['faster'][:,1] - pred['slower'][:,1]
    yaw_difference = pred['right_yaw'][:,0] - pred['left_yaw'][:,0]
    return dict(kind='rise_visual_actor_one_step_probe', device=jax.devices()[0].device_kind,
                fraction_lower_pedal_at_higher_speed=float((speed_difference<0).mean()),
                fraction_less_right_steer_at_higher_right_yaw=float((yaw_difference<0).mean()),
                speed_mps_change=[-2,2], right_yaw_rate_rad_s_change=[-.1,.1], checkpoint_sha256=digest,
                trajectory_sha256=sha256(episode / 'trajectory.npz'), all_decisions=n,
                order=['steering', 'signed_pedal'], range=[-1, 1],
                batched_gpu_reconstruction=error, maximum_allowed_reconstruction_error=tolerance,
                changes_vs_reconstructed={k: stats(v, original) for k, v in pred.items()},
                fraction_steering_more_right_for_right_vs_left_shift=float(
                    (pred['shift_right'][:, 0] > pred['shift_left'][:, 0]).mean()),
                method=('All decisions including approach. Vary speed by 2 m/s or yaw by 0.1 rad/s in either direction, holding other inputs fixed. For the direct camera '
                        'branch, retain the recorded posterior and shift the image 3 pixels horizontally '
                        'with edge padding, or replace rows 12–35 with their per-frame mean RGB. '
                        'For other_posterior, retain the original image and replace the entire '
                        'recurrent state with one from half a recording away, wrapping the index.'),
                limit=('These combinations may be unrealistic. Changes measure sensitivity of a '
                       'single action. They cannot establish lap performance, necessity of memory, '
                       'or transfer to an unseen circuit.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, assess(args.run, args.evaluation))

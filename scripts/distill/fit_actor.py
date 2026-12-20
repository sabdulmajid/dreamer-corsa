"""Fit Dreamer's mean actor to a mixture of direct and feedback-corrected targets.

The fast teacher and the original recovery episodes supply image, motion and
previous commands. Their true control histories drive the adapted RSSM.
Speed and yaw perturbations occur only at the actor input.
"""
import argparse
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import optax
import portal

from corsa_learning.behavior_clone import parameter_digest
from corsa_learning.centerline_teacher import TRACK_HASH
from corsa_learning.common import agent_for, environment, source_provenance, write_json
from corsa_learning.demonstrations import sha256
from corsa_learning.evaluate import checkpoint_digest
from corsa_learning.fit_visual_actor import extract
from corsa_learning.sequence_data import load_episodes
from corsa_learning.visual_actor import VARIANT, actor_input, validate_adapter
from scripts.distill.fit_world import load_motion
from scripts.pace.fit_pace_actor import examples


def student_batch(features, controls, rng, corners, ceiling, bend_accel=15., throttle_gain=.2):
    """Reserve 16 of 256 examples for direct imitation at measured motion."""
    idx = np.concatenate([rng.integers(len(features[1]), size=144), rng.choice(corners, 96)])
    rng.shuffle(idx)
    batch = examples(features, rng, idx, ceiling, bend_accel, throttle_gain)
    # The fast runs form the suffix of the feature arrays.
    row = rng.integers(len(controls), size=16)
    teacher = (*(x[row-len(controls)] for x in features), controls[row])
    return tuple(np.concatenate([a, b]) for a,b in zip(batch, teacher, strict=True))


def fit(agent, features, controls, ceiling, updates, seed, bend_accel=15., throttle_gain=.2):
    model = agent.model
    rng = np.random.default_rng(seed)
    actor = {k:v for k,v in agent.params.items() if k.startswith('pol/')}
    proj = rng.normal(size=(6, features[0].shape[1])).astype(np.float32)
    params = (actor, jax.device_put(proj))
    optimizer = optax.chain(optax.clip_by_global_norm(1.),
        optax.adam(optax.warmup_cosine_decay_schedule(1e-4, 7e-4, min(100,updates//4), updates, 2e-5)))
    state = jax.jit(optimizer.init)(params)
    predict = nj.pure(lambda x: model.pol(x, bdims=1)['action'].pred().astype(jnp.float32))

    def loss(params, latent, camera, motion, target):
        x = actor_input(latent, camera, motion, params[1])
        estimate = predict(params[0], x, seed=0, create=False, modify=False)[1]
        error = estimate - target
        loss = (jnp.sqrt(error**2 + .000025) * jnp.array([2.5, 1.])).mean()
        return loss, jnp.stack([jnp.abs(error[:-16]).mean(0), jnp.abs(error[-16:]).mean(0)])

    @jax.jit
    def update(params, state, *batch):
        (_, metrics), gradient = jax.value_and_grad(loss, has_aux=True)(params, *batch)
        changes, state = optimizer.update(gradient, state, params)
        return optax.apply_updates(params, changes), state, metrics

    vision = features[1]
    corners = np.flatnonzero((np.abs(vision[:, 0]) > 1.5) | (vision[:, 1] < 3.))
    history = []
    for step in range(1, updates+1):
        batch = student_batch(features, controls, rng, corners, ceiling, bend_accel, throttle_gain)
        params, state, error = update(params, state, *jax.device_put(batch))
        if step in (1, updates) or step % 500 == 0:
            history.append({'step':step, 'batch_mae_feedback_and_direct':jax.device_get(error).tolist()})
            print(json.dumps(history[-1], allow_nan=False), flush=True)
    actor, projection = jax.device_get(params)
    if not all(np.isfinite(v).all() for v in actor.values()):
        raise FloatingPointError('Non-finite actor')
    return actor, projection, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--motion', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, action='append', required=True)
    parser.add_argument('--camera', type=Path, required=True)
    parser.add_argument('--logdir', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=8500)
    parser.add_argument('--seed', type=int, default=367)
    parser.add_argument('--bend-accel', type=float, default=15.)
    parser.add_argument('--throttle-gain', type=float, default=.2)
    args = parser.parse_args()
    if not (0 < args.bend_accel <= 65 and 0 < args.throttle_gain <= 1):
        parser.error('Invalid feedback targets')
    if args.updates < 4:
        parser.error('At least four updates required')
    root, out = args.source_run.resolve(), args.logdir.resolve()
    run = json.loads((root/'run.json').read_bytes())
    world = json.loads((root/'summary.json').read_bytes())
    source = source_provenance()
    path = root/'ckpt'/(root/'ckpt/latest').read_text().strip()
    digest = checkpoint_digest(path)
    fast, fast_imports = load_motion(args.motion)
    if (source['simulator_commit'] != run['source']['simulator_commit'] or run.get('visual_actor_variant')
            or world['stage_type'] != 'rise_motion_dynamics' or world['status'] != 'complete'
            or world['checkpoint_sha256'] != digest or world['data'] != fast_imports):
        raise ValueError('Expected a verified adapted Dreamer model')
    env = environment(SimpleNamespace(**run))
    episodes, imports = load_episodes(run, args.dataset, env.obs_space, 100000)
    settings = json.loads((args.camera/'camera.json').read_bytes())
    if (settings['dataset_manifest_sha256'] != [i['dataset_manifest_sha256'] for i in imports]
            or settings['motion_sha256'] != [i['sha256'] for i in fast_imports]
            or settings['training_track'] != 'rwanda_official_short' or settings['track_sha256'] != TRACK_HASH
            or settings['source']['simulator_commit'] != source['simulator_commit']
            or sha256(args.camera/'camera.npz') != settings['camera_sha256']):
        raise ValueError('Unverified camera split or weights')
    with np.load(args.camera/'camera.npz', allow_pickle=False) as archive:
        weights = dict(archive)
    out.mkdir(parents=True, exist_ok=False)
    cfg = elements.Config.load(root/'config.yaml').update({'logdir':str(out)})
    cfg.save(out/'config.yaml')
    portal.setup(ipv6=False)
    agent = agent_for(cfg, env)
    env.close()
    with (path/'agent.pkl').open('rb') as stream:
        saved = pickle.load(stream)
    frozen_digest = parameter_digest(saved['params'])
    counters = dict(saved['counters'])
    agent.load(saved)
    features = extract(agent, episodes + fast, weights, args.seed)
    controls = np.concatenate([ep.data['action'][:-1] for ep in fast])
    print('Extracted posterior, camera and motion', [a.shape for a in features], flush=True)
    ceiling = settings['profile']['max_speed_mps']
    actor, projection, metrics = fit(agent, features, controls, ceiling, args.updates, args.seed,
                                     args.bend_accel, args.throttle_gain)
    adapter = dict(variant=VARIANT, camera=weights, projection=projection)
    validate_adapter(adapter, features[0].shape[1])
    saved['params'].update(actor)
    saved['visual_adapter'] = adapter
    checkpoint = out/'ckpt'/(path.name+'-student')
    checkpoint.mkdir(parents=True)
    with (checkpoint/'agent.pkl').open('wb') as stream:
        pickle.dump(saved, stream, protocol=4)
    with (checkpoint/'agent.pkl').open('rb') as stream:
        verified = pickle.load(stream)
    if (parameter_digest(verified['params']) != frozen_digest or verified['counters'] != counters
            or checkpoint_digest(path) != digest):
        raise RuntimeError('Actor fitting changed frozen parameters or source')
    (checkpoint/'done').write_bytes((path/'done').read_bytes())
    (out/'ckpt/latest').write_text(checkpoint.name)
    history = list(run['training_source_segments'])
    history.extend({'stage_type':'visual_actor_dataset_import','source':source,'import':entry}
                   for entry in imports)
    history.append(dict(stage_type='motion_training_import', source=source,
                        **{'import':{'dataset_manifest_sha256':sha256(args.motion/'manifest.json'),
                                    'episodes':fast_imports}}))
    history.append(dict(stage_type=VARIANT, source=source, source_checkpoint_sha256=digest,
        camera=settings, seed=args.seed, actor_updates=args.updates, training_script_sha256=sha256(__file__),
        bend_accel_mps2=args.bend_accel, throttle_gain=args.throttle_gain,
        trained=['pol/* mean path','continuous camera projection'], speed_limit_mps=ceiling,
        frozen='Adapted encoder, RSSM, decoder, critic, optimizer state and counters',
        labels='16 direct teacher commands plus 240 feedback targets on camera estimates per batch',
        sampling='144 uniform + 96 bends. Vary speed and yaw at 180 actor inputs. 16 additional uniform motion rows.',
        action_history='Only recorded commands drive the adapted RSSM',
        objective='Smooth absolute mean action error, 2.5 times weight on steering',
        transitions=len(features[0]), new_online_environment_observations=0))
    run.update(source=source, training_source_segments=history, logdir='.', platform='cpu',
        behavior_cloning_assisted=True, demonstration_assisted=True, visual_actor_variant=VARIANT,
        evidence_kind='dreamer_with_learned_camera_skip', demonstration_policy_source='motion_distillation',
        behavior_cloning_updates=run.get('behavior_cloning_updates',0)+args.updates,
        camera_training_updates=settings['camera_updates'], evaluation_only=True)
    write_json(out/'run.json',run)
    write_json(out/'summary.json',dict(status='complete', updates=int(agent.n_updates),
        checkpoint_sha256=checkpoint_digest(checkpoint), metrics=metrics, source_checkpoint_sha256=digest,
        visual_actor_variant=VARIANT, camera_training_updates=settings['camera_updates'],
        visual_actor_updates=args.updates, motion_world_updates=world['world_updates'],
        non_actor_parameters_sha256=frozen_digest, unchanged_native_counters=counters,
        training_examples=len(features[0]), direct_teacher_examples=len(controls), driving_success_claim=False))


if __name__ == '__main__':
    main()

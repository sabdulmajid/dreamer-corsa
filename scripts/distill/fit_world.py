"""Offline Dreamer dynamics adaptation on the three fastest RISE student-teacher runs.

Only observed image, motion and the previous requested action enter the model.
Native RL state, counters, critic, reward and continuation heads stay frozen.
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

from corsa_env import ROOT
from corsa_learning.common import agent_for, environment, source_provenance, write_json
from corsa_learning.demonstrations import sha256
from corsa_learning.evaluate import checkpoint_digest
from corsa_learning.sequence_data import Episode, SequenceBatches
from corsa_learning.sequence_objective import parameter_digest, weighted_mean

GROUPS = ('enc/', 'dyn/', 'dec/')
PROOF = ROOT / 'evidence/pace/high-speed-data.json'


def load_motion(folder, probe=False):
    manifest = json.loads((folder/'manifest.json').read_bytes())
    if manifest != json.loads(PROOF.read_bytes()):
        raise ValueError('Expected the verified RISE motion export')
    examples = []
    entries = manifest['episodes'][:1] if probe else manifest['episodes'][1:]
    for meta in entries:
        path = folder/meta['file']
        if sha256(path) != meta['sha256']:
            raise ValueError('Changed motion data')
        with np.load(path, allow_pickle=False) as archive:
            data = {k: archive[k] for k in ('image', 'proprio', 'is_first', 'is_terminal')}
            data['action'] = np.pad(archive['action'], ((0, 1), (0, 0)))
        if (not all(len(x) == meta['observations'] for x in data.values()) or
                not data['is_first'][0] or data['is_first'].sum() != 1 or
                not data['is_terminal'][-1] or data['is_terminal'].sum() != 1):
            raise ValueError('Invalid motion episode')
        data['is_last'] = data['is_terminal'].copy()
        examples.append(Episode(data, ~data['is_last'], 0, int(path.stem[-1])-1))
    return examples, entries


def build_update(model, rate):
    # Directly use upstream Agent.loss's encoder, RSSM loss, decoder and
    # reconstruction scales. No invented reward target or policy gradient.
    def objective(carry, batch):
        obs = {k: batch[k] for k in ('image', 'proprio', 'is_first')}
        reset = obs['is_first']
        enc, _, tokens = model.enc(carry[0], obs, reset, training=False)
        dyn, _, losses, feat, _ = model.dyn.loss(
            carry[1], tokens, {'action': batch['previous_action']}, reset, training=False)
        dec, _, outputs = model.dec(carry[2], feat, reset, training=False)
        losses['image'] = outputs['image'].loss(obs['image'].astype(jnp.float32) / 255.)
        losses['proprio'] = outputs['proprio'].loss(obs['proprio'])
        terms = {k: weighted_mean(v, batch['valid_mask']) for k, v in losses.items()}
        loss = sum(v * model.scales[k] for k,v in terms.items())
        return loss, ((enc, dyn, dec), terms)
    pure = nj.pure(objective)
    def loss(params, carry, batch, seed):
        _, result, _, modified, created = pure(params, carry, batch, seed=seed,
                                                create=False, modify=True, track=True)
        if modified or created:
            raise RuntimeError('Unexpected world-model state changes')
        return result
    optimizer = optax.chain(optax.clip_by_global_norm(1.), optax.adam(rate))
    @jax.jit
    def update(params, state, carry, batch, seed):
        (total, (carry, terms)), grads = jax.value_and_grad(loss, has_aux=True)(params, carry, batch, seed)
        changes, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, changes), state, carry, dict(total=total, **terms)
    return optimizer, update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--motion', type=Path, required=True)
    parser.add_argument('--logdir', type=Path, required=True)
    parser.add_argument('--passes', type=int, default=2)
    parser.add_argument('--rate', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=367)
    args = parser.parse_args()
    if args.passes < 1 or not 0 < args.rate <= .001:
        parser.error('Use a positive pass count and rate no higher than .001')
    root, out = args.source_run.resolve(), args.logdir.resolve()
    episodes, imports = load_motion(args.motion)
    run = json.loads((root/'run.json').read_bytes())
    provenance = source_provenance()
    path = root/'ckpt'/(root/'ckpt/latest').read_text().strip()
    digest = checkpoint_digest(path)
    if (run.get('backend') != 'game' or run['tracks'] != 'rwanda_official_short' or
            provenance['simulator_commit'] != run['source']['simulator_commit'] or
            run.get('visual_actor_variant') or
            digest != json.loads((root/'summary.json').read_bytes())['checkpoint_sha256']):
        raise ValueError('Use an original native RISE-only checkpoint')
    out.mkdir(parents=True, exist_ok=False)
    cfg = elements.Config.load(root/'config.yaml').update({
        'logdir': str(out.resolve()), 'jax.platform': 'cpu',
        'jax.prealloc': False, 'jax.compute_dtype': 'float32'})
    cfg.save(out/'config.yaml')
    env = environment(SimpleNamespace(**run))
    portal.setup(ipv6=False)
    agent = agent_for(cfg, env)
    env.close()
    with (path/'agent.pkl').open('rb') as f:
        saved = pickle.load(f)
    agent.load(saved)
    params = {k:v for k,v in agent.params.items() if k.startswith(GROUPS)}
    before = {k: parameter_digest(params, (k,)) for k in GROUPS}
    frozen = parameter_digest(saved['params'], GROUPS, exclude=True)
    optimizer, update = build_update(agent.model, args.rate)
    state = jax.jit(optimizer.init)(params)
    batch, length = len(episodes), 32
    updates = (max(len(ep.data['image']) for ep in episodes) + length-1)//length
    metrics = []
    for epoch in range(args.passes):
        sampler = SequenceBatches(episodes, batch, length, args.seed+epoch, 0.)
        carry = agent.init_train(batch)[:3]
        for step in range(updates):
            data, _ = sampler.next()
            key = np.random.SeedSequence([args.seed, epoch, step]).generate_state(2)
            params, state, carry, result = update(params, state, carry, jax.device_put(data), jax.device_put(key))
            values = {k:float(v) for k,v in jax.device_get(result).items()}
            if not np.isfinite(list(values.values())).all():
                raise FloatingPointError('Nonfinite training loss')
            metrics.append(values)
            if not step % 20 or step == updates-1:
                print(len(metrics), values, flush=True)
    params = jax.device_get(params)
    if not all(np.isfinite(x).all() for x in params.values()):
        raise ValueError('Nonfinite world weights')
    saved['params'].update(params)
    after = {k: parameter_digest(params, (k,)) for k in GROUPS}
    if not all(before[k]!=after[k] for k in GROUPS) or frozen != parameter_digest(saved['params'], GROUPS, exclude=True):
        raise ValueError('Unexpected world training parameter changes')
    ckpt = out/'ckpt'/(path.name+'-motion')
    ckpt.mkdir(parents=True)
    with (ckpt/'agent.pkl').open('wb') as stream:
        pickle.dump(saved, stream, protocol=4)
    (ckpt/'done').write_bytes((path/'done').read_bytes())
    (out/'ckpt/latest').write_text(ckpt.name)
    stage = dict(stage_type='rise_motion_dynamics', source=provenance,
                 training_script_sha256=sha256(__file__), source_checkpoint_sha256=digest,
                 data=imports, replay_transitions=sum(x['transitions'] for x in imports),
                 trainable=list(GROUPS), before=before, after=after, frozen_sha256=frozen,
                 objective='Native image, proprio, representation and dynamics losses',
                 frozen='Native RL optimizer, counters, reward, continuation, critic, actor',
                 seed=args.seed, learning_rate=args.rate, optimizer='Adam, global norm clipped to 1',
                 sequence_length=length, batch_size=batch, passes=args.passes, world_updates=len(metrics),
                 new_online_environment_observations=0, privileged_state_in_model_inputs=False)
    run['training_source_segments'].append(stage)
    run.update(source=provenance, platform='cpu', logdir='.', evaluation_only=True,
               motion_world_updates=len(metrics))
    write_json(out/'run.json', run)
    write_json(out/'summary.json', dict(**stage, status='complete', checkpoint_sha256=checkpoint_digest(ckpt),
        updates=saved['counters']['updates'], first_loss=metrics[0], last_loss=metrics[-1]))
    write_json(out/'metrics.json', metrics)


if __name__ == '__main__':
    main()

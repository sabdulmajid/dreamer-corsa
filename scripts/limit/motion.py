"""Train an auxiliary motion decoder on RISE. No action selection or simulator access.

Two regressions predict changes in speed and yaw rate over one 40 ms step.
Both take the previous motion and current action. The second also takes the
deterministic component of Dreamer's recurrent state after imagining the action.
At evaluation only predictions feed the next motion input for all 32 steps.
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

from corsa_learning.common import agent_for, environment, write_json
from corsa_learning.evaluate import checkpoint_digest
from corsa_learning.transfer import digest
from scripts.distill.fit_world import load_motion
from scripts.distill.fit_probe import windows

SEEDS = (678, 679, 680)


def build_imaginer(agent):
    model = agent.model
    params = {k:v for k,v in agent.params.items() if k.startswith(('enc/', 'dyn/'))}

    def forward(obs, previous, commands):
        reset = jnp.zeros(previous.shape[:2], bool).at[:, 0].set(True)
        _, _, tokens = model.enc({}, obs, reset, training=False)
        state, _, _ = model.dyn.observe(model.dyn.initial(len(previous)), tokens,
                                      {'action':previous}, reset, training=False)
        _, future, _ = model.dyn.imagine(state, {'action':commands}, commands.shape[1], training=False)
        return future['deter']

    pure = nj.pure(forward)

    @jax.jit
    def run(params, obs, previous, commands, rng):
        _, value, _, updated, created = pure(params, obs, previous, commands,
                                              seed=rng, create=False, modify=True, track=True)
        if updated or created:
            raise RuntimeError('Frozen model changed')
        return value

    def imagine(obs, previous, commands, seed):
        rng = np.random.SeedSequence(seed).generate_state(2)
        return np.asarray(jax.device_get(run(params, *jax.device_put((obs, previous, commands, rng)))))
    return imagine


def design(motion, previous_motion, action, previous_action):
    """All arrays align at the current decision. No geometry, speed label or future sensor."""
    speed, yaw = motion[..., 0]/60., motion[..., 1]
    ds, dy = speed*60 - previous_motion[...,0], yaw-previous_motion[...,1]
    steering, pedal = action[...,0], action[...,1]
    old_steer, old_pedal = previous_action[...,0], previous_action[...,1]
    gas, brake = np.maximum(pedal,0), np.maximum(-pedal,0)
    return np.stack([np.ones_like(speed), speed, speed**2, gas, brake, gas*speed, brake*speed,
        gas*speed**2, brake*speed**2, ds, old_pedal, np.abs(yaw), np.abs(steering), yaw*steering,
        yaw, steering, old_steer, dy, yaw*speed, steering*speed, yaw*speed**2, steering*speed**2,
        yaw*gas, yaw*brake, steering*gas, steering*brake,
        yaw*np.abs(yaw), steering*np.abs(steering)], axis=-1)


def fit(inputs, target, latent=None):
    x = inputs.reshape(-1,inputs.shape[-1]).astype(np.float64)
    y = target.reshape(-1,2).astype(np.float64)
    if latent is not None:
        # Penalise the larger latent feature bank separately. Fixed before scoring.
        x = np.concatenate([x, latent.reshape(len(x),-1)*.005], axis=1)
    gram = x.T @ x
    weights = np.linalg.solve(gram + np.eye(len(gram))*.5, x.T@y)
    if not np.isfinite(weights).all():
        raise ValueError('Non-finite motion head')
    return weights


def rollout(weights, context, previous, actions, latent=None):
    older, now, prior = context[:,-2], context[:,-1], previous[:,-1]
    output = []
    for t in range(actions.shape[1]):
        act = actions[:,t]
        x = design(now,older,act,prior)
        if latent is not None:
            x = np.concatenate([x, latent[:,t]*.005],axis=-1)
        delta = x @ weights
        older, now, prior = now, now+delta, act
        output.append(now)
    return np.stack(output,axis=1)


def score(predictions, truth):
    errors = np.mean([np.abs(x-truth) for x in predictions],axis=(0,1))*[3.6,1]
    if not np.isfinite(errors).all():
        raise ValueError('Non-finite open-loop prediction')
    def row(x):
        return dict(speed_mae_kmh=float(x[0]), yaw_rate_mae_rad_s=float(x[1]))
    return dict(mean=row(errors.mean(0)),steps={str(i):row(errors[i-1]) for i in (1,8,16,32)})


def learn(episodes, imagine):
    batches = [windows(ep.data) for ep in episodes]
    obs, prev, act, truth = jax.tree.map(lambda *rows: np.concatenate(rows), *batches)
    # Each row starts with the last two observed frames. The supervised training
    # rows use the real motion up to each decision. Only the targets look ahead.
    history = np.concatenate([obs['proprio'][:,-2:], truth['proprio']],axis=1)
    x = design(history[:,1:-1],history[:,:-2],act,np.concatenate([prev[:,-1:],act[:,:-1]],axis=1))
    change = truth['proprio'] - history[:,1:-1]
    latent = imagine(obs,prev,act,SEEDS[0])
    return dict(action_motion=fit(x,change), augmented=fit(x,change,latent)),len(act)


def evaluate(data, weights, imagine):
    obs,prev,act,truth = windows(data)
    start, y = obs['proprio'], truth['proprio']
    no_memory = rollout(weights['action_motion'],start,prev,act)
    predictions = [rollout(weights['augmented'],start,prev,act,imagine(obs,prev,act,seed)) for seed in SEEDS]
    return dict(disjoint_windows=len(act), repeat_last=score([start[:,-1:]],y),
                action_motion=score([no_memory],y), augmented=score(predictions,y))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('world','motion','out'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--student-episode',type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    train, inputs = load_motion(args.motion)
    probe, unused = load_motion(args.motion,probe=True)
    cfg = elements.Config.load(args.world.resolve()/'config.yaml').update({
        'logdir':str(args.out.resolve()),'jax.platform':'cpu', 'jax.prealloc':False})
    meta = json.loads((args.world/'summary.json').read_bytes())
    ckpt = args.world/'ckpt'/(args.world/'ckpt/latest').read_text().strip()
    if (meta['stage_type']!='rise_motion_dynamics' or meta['data']!=inputs or
            checkpoint_digest(ckpt)!=meta['checkpoint_sha256']):
        raise ValueError('World checkpoint mismatch')
    portal.setup(ipv6=False)
    env = environment(SimpleNamespace(**json.loads((args.world/'run.json').read_bytes())))
    agent = agent_for(cfg,env)
    env.close()
    with (ckpt/'agent.pkl').open('rb') as f:
        agent.load(pickle.load(f))
    imagine = build_imaginer(agent)
    weights,count = learn(train, imagine)
    np.savez(args.out/'head.npz',**weights)
    report = dict(kind='Offline motion readout. No driver uses this diagnostic.',
        script_sha256=digest(__file__), world_sha256=meta['checkpoint_sha256'],
        head_sha256=digest(args.out/'head.npz'), track='rwanda_official_short',
        training=[r['sha256'] for r in inputs], training_windows=count, training_seed=SEEDS[0],
        seeds=list(SEEDS), observed_steps=32, predicted_steps=32, dt_s=.04,
        protocol='Disjoint same-circuit windows. Known commands. No measurements after the context. '
                 'Mean over windows and forecast steps. The motion-only model uses the same commands.',
        heldout_motion=dict(source_sha256=unused[0]['sha256'], **evaluate(probe[0].data,weights,imagine)))
    if args.student_episode:
        episode=args.student_episode/'trajectory.npz'
        proof=json.loads((Path(__file__).resolve().parents[2]/'evidence/distill/rise-audit.json').read_text())
        if digest(episode)!=proof['episodes'][0]['files_sha256']['trajectory.npz']:
            raise ValueError('Expected v0.4 student RISE run')
        with np.load(episode,allow_pickle=False) as data:
            report['student']=dict(source_sha256=digest(episode), **evaluate(data,weights,imagine))
    write_json(args.out/'results.json',report)
    for k in ('heldout_motion','student'):
        if k in report:
            print(k,{m: report[k][m]['mean'] for m in ('repeat_last','action_motion','augmented')})


if __name__ == '__main__':
    main()

"""Compare fitted motion laps with the unused RISE lap and test action sensitivity."""
import argparse
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

import elements
import jax
import numpy as np
import portal

from corsa_learning.common import agent_for, environment, write_json
from corsa_learning.evaluate import checkpoint_digest
from scripts.distill.fit_world import GROUPS, load_motion
from scripts.distill.fit_probe import forecast, metrics, summary, windows


def displace(commands):
    """Rotate whole action windows across contexts. Keep all within-window order."""
    if len(commands) < 2:
        raise ValueError('At least two windows are required')
    return np.roll(commands,len(commands)//2,axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', type=Path, required=True)
    parser.add_argument('--world', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    train, fitted = load_motion(args.motion)
    probe, excluded = load_motion(args.motion, probe=True)
    cfg = elements.Config.load(args.world.resolve()/'config.yaml')
    stage = json.loads((args.world/'summary.json').read_bytes())
    ckpt = args.world/'ckpt'/(args.world/'ckpt/latest').read_text().strip()
    if (stage['stage_type'] != 'rise_motion_dynamics' or stage['data'] != fitted
            or stage['checkpoint_sha256'] != checkpoint_digest(ckpt)):
        raise ValueError('Expected the adapted Dreamer model')
    portal.setup(ipv6=False)
    env = environment(SimpleNamespace(**json.loads((args.world/'run.json').read_bytes())))
    agent = agent_for(cfg,env)
    env.close()
    with (ckpt/'agent.pkl').open('rb') as stream:
        agent.load(pickle.load(stream))
    predict = forecast(agent.model)
    params = {name:v for name,v in agent.params.items() if name.startswith(GROUPS)}
    seeds = [678,679,680]
    report = dict(checkpoint_sha256=stage['checkpoint_sha256'], track='rwanda_official_short',
        scope='All four drives share one training circuit. Only race01 was excluded from fitting.',
        method='Disjoint 32-frame contexts predict 32 steps with the observed commands or '
               'a fixed rotation of the command windows. Same recurrent seeds. '
               'The rotation measures sensitivity. It cannot recover counterfactual trajectories.',
        seeds=seeds,episodes=[])
    for ep, entry in zip(probe+train, excluded+fitted, strict=True):
        obs,prev,action,truth = windows(ep.data)
        row = dict(episode=entry['file'], used_for_fit=entry in fitted, windows=len(prev),
                   repeat_last=summary([metrics(truth,{k:v[:,-1:] for k,v in obs.items()})])['mean'])
        obs,prev = jax.device_put((obs,prev))
        for key, commands in [('recorded',action), ('displaced',displace(action))]:
            scores = []
            for seed in seeds:
                rng = jax.device_put(np.random.SeedSequence(seed).generate_state(2))
                scores.append(metrics(truth,jax.device_get(predict(params,obs,prev,jax.device_put(commands),rng))))
            row[key] = summary(scores)['mean']
        print(entry['file'], row['recorded'], row['displaced'], flush=True)
        report['episodes'].append(row)
    write_json(args.output,report)


if __name__ == '__main__':
    main()

"""Post-test diagnostic. Compare the two frozen world models on identical new-venue clips."""
import argparse
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

import elements
import jax
import numpy as np
import portal

from corsa_learning.audit_policy import observation_spaces
from corsa_learning.common import agent_for
from corsa_learning.transfer import PROTOCOL, digest, identity, read
from scripts.distill.fit_probe import GROUPS, forecast, metrics, summary, windows


def clips(records, drives):
    arrays, groups = [], []
    for row in records:
        if row['split'] != 'test':
            continue
        name = row['role']+'-'+row['track_id']
        path = drives/name/'episode-000/trajectory.npz'
        if not row['exact_replay'] or digest(path) != row['trajectory_sha256']:
            raise ValueError('Missing prior replay or altered recording')
        with np.load(path, allow_pickle=False) as data:
            count = len(data['image'])//64
            groups.append(dict(recording=name, windows=count))
            if count:
                arrays.append(windows(data))
    if not arrays:
        raise ValueError('No complete matching context and prediction windows')
    # Split each drive independently before batching. Never forecast across a reset.
    return jax.tree.map(lambda *a: np.concatenate(a, axis=0), *arrays), groups


def compare(truth, forecasts, groups):
    def part(d, start, stop):
        return {k:v[start:stop] for k,v in d.items()}
    def score(start, stop):
        return summary([metrics(part(truth,start,stop),part(x,start,stop)) for x in forecasts])
    by_drive, i = {}, 0
    for g in groups:
        end = i+g['windows']
        if end>i:
            by_drive[g['recording']] = score(i,end)['mean']
        i = end
    return dict(**score(0,i), recordings=by_drive)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('baseline','student','freeze','drives','audit','out'):
        p.add_argument('--'+flag,type=Path,required=True)
    a = p.parse_args()
    audit, pair = read(a.audit), read(a.freeze)
    if digest(a.freeze) != audit['freeze_sha256']:
        raise ValueError('Changed pair')
    spec = read(PROTOCOL)
    expected = [(role, track) for role in spec['policy_roles'] for track in spec['tests']]
    actual = [(row['role'], row['track_id']) for row in audit['results'] if row['split'] == 'test']
    if (actual != expected or any(row['checkpoint_sha256'] != pair['learners'][row['role']]['checkpoint_sha256']
                                  for row in audit['results'])):
        raise ValueError('Expected both registered drivers on every reserved venue in protocol order')
    (obs,prev,commands,truth), groups = clips(audit['results'], a.drives)
    seeds = [678,679,680]
    report = dict(scope='Post-test diagnostic. Frozen models. Disjoint 32-frame contexts and 32-frame futures. '
                  'Recorded actions only after the context. Average over posterior seeds, then weight all windows equally. '
                  'Includes approaches. Samples from the same recording are correlated. Excludes Spielberg.',
                  seeds=seeds, decision_s=.04, groups=groups, audit_sha256=digest(a.audit),
                  repeat_last=compare(truth,[{k:v[:,-1:] for k,v in obs.items()}],groups))
    obs, prev, commands = jax.device_put((obs, prev, commands))
    portal.setup(ipv6=False)
    shape = SimpleNamespace(obs_space=observation_spaces(),
        act_space={'action': elements.Space(np.float32, (2,),-1,1)})
    for role in spec['policy_roles']:
        learner = getattr(a,role).resolve()
        if identity(learner) != pair['learners'][role]:
            raise ValueError('Unregistered checkpoint')
        cfg = elements.Config.load(learner/'config.yaml').update({'logdir':str(a.out.resolve().parent),
            'jax.platform':'cpu','jax.compute_dtype':'float32','jax.prealloc':False})
        agent = agent_for(cfg,shape)
        with (learner/'ckpt'/pair['learners'][role]['checkpoint_id']/'agent.pkl').open('rb') as f:
            agent.load(pickle.load(f))
        predict = forecast(agent.model)
        params = {k:v for k,v in agent.params.items() if k.startswith(GROUPS)}
        forecasts = []
        for seed in seeds:
            rng = jax.device_put(np.random.SeedSequence(seed).generate_state(2))
            forecasts.append(jax.device_get(predict(params,obs,prev,commands,rng)))
        report[role] = compare(truth,forecasts,groups)
    with a.out.open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write('\n')
    for name in ('repeat_last','baseline','student'):
        print(name, report[name]['mean'])


if __name__ == '__main__':
    main()

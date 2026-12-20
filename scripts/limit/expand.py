"""Compare RISE motion readouts with and without an extra training circuit.

The second generated parent is an offline development check. Neither the
frozen encoder nor the actor trains on generated layouts in this comparison.
"""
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
from corsa_learning.transfer import digest, read
from scripts.distill.fit_world import load_motion
from scripts.distill.fit_probe import windows
from scripts.variants.generate import layout, signature
from scripts.limit.motion import SEEDS, build_imaginer, design, evaluate, fit


def reference(folder, seed):
    a = read(folder/'audit.json')
    s = read(folder/'summary.json')
    spec=layout(seed,0,seed==1)
    if (s['id']!='dc_arc_'+signature(spec)[:16] or s['parent_id']!=spec['parent_id'] or
            a['data_sha256'] != digest(folder/'data.npz') or
            digest(folder/'summary.json') != a['summary_sha256'] or
            digest(folder/'reference.mp4') != a['video_sha256'] or
            a['split'] != s['split'] or s['split'] != 'train' or
            a['track_id'] != s['id'] or a['parent_id'] != s['parent_id'] or
            s['seed'] != 0 or s['vehicle'] != 'lc26' or
            s['controller'] != 'native_reference' or not s['teacher_enabled'] or
            s['reason'] != 'lap_complete' or s['off_track_s'] or s['contact_s'] or
            s['ticks'] != 20*a['transitions']):
        raise ValueError('Expected a verified demonstration from the specified training parent')
    with np.load(folder/'data.npz',allow_pickle=False) as f:
        data = dict(f)
    if (set(data) != {'image','proprio','action'} or
            {k:list(v.shape) for k,v in data.items()} != a['shapes']):
        raise ValueError('Unexpected demonstration inputs')
    return data, {k:a[k] for k in ('track_id','parent_id','data_sha256','transitions')}


def matrix(episodes,imagine):
    obs,prev,act,truth = jax.tree.map(lambda *a:np.concatenate(a),*[windows(ep) for ep in episodes])
    history = np.concatenate([obs['proprio'][:,-2:],truth['proprio']],axis=1)
    x = design(history[:,1:-1],history[:,:-2],act,np.concatenate([prev[:,-1:],act[:,:-1]],axis=1))
    return x, truth['proprio']-history[:,1:-1], imagine(obs,prev,act,SEEDS[0])


def datasets(original,extra):
    count = len(original[0])
    more = len(extra[0])
    if not 0 < more < count:
        raise ValueError('Need fewer supplement windows than RISE windows')
    keep = np.random.default_rng(367).permutation(count)[:count-more]
    return dict(rise=original,
        equal_count=tuple(np.concatenate([a[keep],b]) for a,b in zip(original,extra,strict=True)),
        expanded=tuple(np.concatenate([a,b]) for a,b in zip(original,extra,strict=True)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('world','motion','extra','development','out'):
        p.add_argument('--'+name,required=True,type=Path)
    args=p.parse_args()
    train, inputs=load_motion(args.motion)
    probe, unused=load_motion(args.motion,probe=True)
    extra, first=reference(args.extra,0)
    development, second=reference(args.development,1)
    if first['parent_id']==second['parent_id'] or first['track_id']==second['track_id']:
        raise ValueError('Related development geometry')
    meta=read(args.world/'summary.json')
    ckpt=args.world/'ckpt'/(args.world/'ckpt/latest').read_text().strip()
    if (meta['stage_type']!='rise_motion_dynamics' or meta['data']!=inputs or
            checkpoint_digest(ckpt)!=meta['checkpoint_sha256']):
        raise ValueError('Unregistered world')
    args.out.mkdir(parents=True,exist_ok=False)
    cfg=elements.Config.load(args.world.resolve()/'config.yaml').update({
        'logdir':str(args.out.resolve()), 'jax.platform':'cpu','jax.prealloc':False})
    portal.setup(ipv6=False)
    env=environment(SimpleNamespace(**read(args.world/'run.json')))
    agent=agent_for(cfg,env)
    env.close()
    with (ckpt/'agent.pkl').open('rb') as stream:
        agent.load(pickle.load(stream))
    imagine=build_imaginer(agent)
    banks=datasets(matrix([e.data for e in train],imagine),matrix([extra],imagine))
    report=dict(scope='Offline development only. Frozen RISE DreamerV3 and auxiliary motion head. '
        'Compare RISE only, replacement at equal window count and all available windows. '
        'Each training window contributes 32 targets. No actor training, new test drive or new test venue.',
        world_sha256=meta['checkpoint_sha256'], extra=first, development=second,
        rise_probe_sha256=unused[0]['sha256'], extra_windows=len(banks['expanded'][0])-len(banks['rise'][0]),
        seeds=SEEDS, subset_seed=367, decoder_sha256=digest(Path(__file__).with_name('motion.py')),
        script_sha256=digest(__file__), experiments={})
    for name,(x,y,z) in banks.items():
        weights=dict(action_motion=fit(x,y),augmented=fit(x,y,z))
        file=args.out/(name+'.npz')
        np.savez(file,**weights)
        results=dict(training_windows=len(x), head_sha256=digest(file),
                     rise=evaluate(probe[0].data,weights,imagine),
                     generated=evaluate(development,weights,imagine))
        report['experiments'][name]=results
        print(name,results['rise']['augmented']['mean'],results['generated']['augmented']['mean'],flush=True)
    write_json(args.out/'results.json', report)


if __name__=='__main__':
    main()

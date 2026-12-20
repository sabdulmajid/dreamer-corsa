"""Fine-tune copies of the RISE Dreamer world at matched compute, with and without new roads.

The two models change only the encoder, recurrent dynamics and decoder. They are
offline forecasting experiments. They cannot replace a driver's checkpoint.
"""
import argparse
from pathlib import Path
import pickle
from types import SimpleNamespace

import elements
import jax
import numpy as np
import portal

from corsa_learning.common import agent_for, environment, write_json
from corsa_learning.evaluate import checkpoint_digest
from corsa_learning.sequence_objective import parameter_digest
from corsa_learning.transfer import digest, read
from scripts.distill.fit_probe import forecast, metrics, summary, windows
from scripts.distill.fit_world import build_update, GROUPS, load_motion
from scripts.limit.expand import reference
from scripts.limit.motion import SEEDS

PROOF = Path(__file__).resolve().parents[2]/'evidence/limit'
SEED, RATE, PASSES, BATCH = 367, 1e-4, 2, 3


def blocks(data):
    """Use complete chunks only. No carry or action crosses a block boundary."""
    image, motion, controls = (data[k] for k in ('image','proprio','action'))
    n=len(image)//64
    if not n or len(image)!=len(motion) or len(controls) not in {len(image)-1,len(image)}:
        raise ValueError('Unaligned observations and commands')
    ix=np.arange(n*64).reshape(n,64)
    prev=np.zeros((n,64,2),np.float32)
    prev[:,1:]=controls[ix[:,:-1]]
    return dict(image=image[ix],proprio=motion[ix],previous_action=prev,
                is_first=ix%64==0,valid_mask=np.ones_like(ix,bool))


def paired(original, extra):
    """Identical sampling order, with exactly 46 windows replaced at fixed random indices."""
    n,m=len(original['image']),len(extra['image'])
    if not 0<m<n or n%BATCH:
        raise ValueError('Invalid source counts')
    ids=np.random.default_rng(SEED).permutation(n)[n-m:]
    mixed={k:v.copy() for k,v in original.items()}
    for k,v in mixed.items():
        v[ids]=extra[k]
    return dict(rise=original,mixed=mixed)


def train(agent, params, batches, optimizer, update, smoke):
    opt=jax.jit(optimizer.init)(params)
    n=len(batches['image'])
    initial=agent.init_train(BATCH)[:3]
    step=0
    for epoch in range(PASSES):
        ix=np.random.default_rng(SEED+1+epoch).permutation(n).reshape(-1,BATCH)
        for rows in ix:
            carry=initial
            for start in (0,32):
                chunk={k:x[rows,start:start+32] for k,x in batches.items()}
                key=np.random.SeedSequence([SEED,step]).generate_state(2)
                params,opt,carry,loss=update(params,opt,carry,jax.device_put(chunk),jax.device_put(key))
                if not np.isfinite(float(loss['total'])):
                    raise ValueError('Nonfinite world loss')
                step+=1
                if step%38==0 or step==2:
                    print('Updates',step,flush=True)
            if smoke:
                return params,step
    return params,step


def evaluate(params, data, predict, smoke):
    obs,previous,commands,truth=windows(data)
    if smoke:
        obs,previous,commands,truth=jax.tree.map(lambda a:a[:1],(obs,previous,commands,truth))
    last=summary([metrics(truth,{k:v[:,-1:] for k,v in obs.items()})])
    args=jax.device_put((obs,previous,commands))
    scores=[]
    for seed in (SEEDS[:1] if smoke else SEEDS):
        rng=jax.device_put(np.random.SeedSequence(seed).generate_state(2))
        scores.append(metrics(truth,jax.device_get(predict(params,*args,rng))))
    return dict(windows=len(previous),repeat_last=last,dreamer=summary(scores))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('world','motion','extra','development','pace','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    train_eps, imports=load_motion(a.motion)
    (probe,),(held,)=load_motion(a.motion,probe=True)
    extra, first=reference(a.extra,0)
    dev, second=reference(a.development,1)
    student=a.pace/'trajectory.npz'
    episode,=read(PROOF/'a/audit.json')['episodes']
    sources=read(PROOF/'expanded.json')
    meta=read(a.world/'summary.json')
    ckpt=a.world/'ckpt'/(a.world/'ckpt/latest').read_text().strip()
    if (first!=sources['extra'] or second!=sources['development'] or first['parent_id']==second['parent_id']
            or digest(student)!=episode['files_sha256']['trajectory.npz']
            or meta['data']!=imports or meta['checkpoint_sha256']!=sources['world_sha256']
            or checkpoint_digest(ckpt)!=sources['world_sha256'] or held['sha256']!=sources['rise_probe_sha256']):
        raise ValueError('Expected original checkpoint and disjoint verified recordings')
    with np.load(student,allow_pickle=False) as f:
        tests=dict(motion01=probe.data,generated1=dev,pace_a={k:f[k] for k in ('image','proprio','action')})
    rise=jax.tree.map(lambda *x:np.concatenate(x),*[blocks(ep.data) for ep in train_eps])
    banks=paired(rise,blocks(extra))
    a.out.mkdir(parents=True,exist_ok=False)
    cfg=elements.Config.load(a.world.resolve()/'config.yaml').update({
        'logdir':str(a.out.resolve()), 'jax.platform':'cpu','jax.prealloc':False,'jax.compute_dtype':'float32'})
    portal.setup(ipv6=False)
    env=environment(SimpleNamespace(**read(a.world/'run.json')))
    agent=agent_for(cfg,env)
    env.close()
    with (ckpt/'agent.pkl').open('rb') as f:
        agent.load(pickle.load(f))
    initial={k:v for k,v in agent.params.items() if k.startswith(GROUPS)}
    def hashes(weights):
        return {k:parameter_digest(weights,(k,)) for k in GROUPS}
    before=hashes(initial)
    optimizer,update=build_update(agent.model,RATE)
    predict=forecast(agent.model)
    report=dict(scope='Offline development on training tracks. No actor fitting or lap.',
        script_sha256=digest(__file__), smoke=a.smoke, world_sha256=meta['checkpoint_sha256'],
        rise_train=[r['sha256'] for r in imports], generated_train=first,
        excluded_recordings=dict(motion01=held['sha256'],generated1=second['data_sha256'],pace_a=digest(student)),
        training_seed=SEED,forecast_seeds=SEEDS[:1] if a.smoke else SEEDS, rate=RATE,
        batch=BATCH, length=32, windows=len(rise['image']), replaced=len(extra['image'])//64,
        protocol='Same budget. Reset every 64 steps. Observe 32, predict 32 from commands. '
                 'Errors average all forecast steps, windows and sampling seeds.',
        experiments={})
    for key in ('base','rise','mixed'):
        print(key,flush=True)
        params,steps=(initial,0) if key=='base' else train(agent,initial,banks[key],optimizer,update,a.smoke)
        if hashes(initial)!=before or key!='base' and any(v==before[k] for k,v in hashes(params).items()):
            raise ValueError('Incorrect parameter changes')
        record=dict(updates=steps,parameters=hashes(params))
        if steps:
            path=a.out/(key+'.npz')
            np.savez(path,**jax.device_get(params))
            record['weights_sha256']=digest(path)
        for name,data in tests.items():
            record[name]=evaluate(params,data,predict,a.smoke)
            print(name,record[name]['dreamer']['mean'],flush=True)
        report['experiments'][key]=record
    write_json(a.out/'results.json',report)


if __name__=='__main__':
    main()

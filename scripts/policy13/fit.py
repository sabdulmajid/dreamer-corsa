"""Fit the native Dreamer mean actor and its two input projections."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import optax
import portal
from corsa_env.env import CorsaEnv
from corsa_learning.common import agent_for, configuration
from corsa_learning.portable import WEIGHTS_SHA256
from scripts.line12.fit import digest
from scripts.line12.policy import read_model
from .policy import WIDTH, features
from .targets import commands

SEED=367
PIN='0196744b7396f0ef3c70976b17adfa12d93af3339196b530e1388d879d3d9662'
LINE='05479d0841cba658c037c2ffbf7ee4b633106184b1a2790ba64c3ca35dafd7c2'


def training_rows(data):
    if digest(data)!=PIN:
        raise ValueError('Unexpected recurrent features')
    with np.load(data,allow_pickle=False) as z:
        d={k:z[k] for k in z.files}
    if d['latent'].shape!=(52680,640) or not all(np.isfinite(x).all() for x in d.values()):
        raise ValueError('Invalid feature array')
    d['original']=np.where(d['edges'][:,None],d['edge_camera'],d['original'])
    ep=d['episode']
    direct=ep<10
    displaced=(ep>=10)&(ep<30)
    hard=displaced&((abs(d['lateral_offset'])>2.)|(abs(d['proprio'][:,1])>.55))
    corners=abs(d['bend'])>1.
    sets=[direct,displaced,hard,corners,ep>=30,d['launch']]
    return d,[np.flatnonzero(x) for x in sets]


def batch(d,pools,rng,noise=True):
    idx=np.concatenate([rng.choice(pool,count) for pool,count in zip(pools,(64,72,40,32,40,8),strict=True)])
    rng.shuffle(idx)
    samples={k:v[idx] for k,v in d.items()}
    motion=samples['proprio'].copy()
    if noise:
        # Keep half the observed motion readings. Stress the other half at
        # the policy input without synthesizing images or recurrent states.
        n=len(idx)//2
        v=samples['speed'][:n]
        motion[:n,0]=np.clip(v+rng.uniform(-6.,10.,n),5.,90.)
        motion[:n,1]=np.clip(motion[:n,1]+rng.normal(0.,.29,n),-1.8,1.8)
    target=commands(samples,motion)
    return samples['latent'],samples['original'],samples['line_camera'],motion,samples['edges'],target


def fit(args):
    if digest(args.line)!=LINE or digest(args.weights)!=WEIGHTS_SHA256:
        raise ValueError('Wrong source checkpoints')
    args.out.mkdir(parents=True,exist_ok=False)
    d,pools=training_rows(args.data)
    line=read_model(args.line)
    with np.load(args.weights,allow_pickle=False) as z:
        initial={k:z[k] for k in z.files if k.startswith('pol/') or k=='projection'}
    initial['path_projection']=np.zeros((WIDTH,640),np.float32)
    portal.setup(ipv6=False)
    cfg=configuration(SimpleNamespace(model='size1m',logdir=args.out.resolve(),seed=SEED,
                          platform='cuda' if args.gpu else 'cpu',batch_size=8,batch_length=64))
    cfg=cfg.update({'jax.compute_dtype':'float32'})
    env=CorsaEnv(backend='mock')
    agent=agent_for(cfg,env)
    env.close()
    device=jax.devices()[0]
    if args.gpu and device.platform!='gpu':
        raise RuntimeError('GPU not active')
    print(device,flush=True)
    steps=40 if args.pilot else 3600
    params=jax.device_put(initial)
    native=nj.pure(lambda x:agent.model.pol(x,bdims=1)['action'].pred().astype(jnp.float32))
    lr=optax.warmup_cosine_decay_schedule(1e-5,1.1e-4,min(100,steps//4),steps,8e-6)
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adam(lr))
    state=jax.jit(opt.init)(params)

    def objective(p,b):
        lat,original,local,motion,edges,target=b
        x=features(lat,original,local,motion,edges,p['projection'],p['path_projection'])
        u=native(p,x,seed=0,create=False,modify=False)[1]
        e=u-target
        cost=jnp.sqrt(e**2+.0001)
        return (cost[:,0]*5.+cost[:,1]).mean(),jnp.abs(e).mean(0)

    @jax.jit
    def update(p,state,b):
        (_,error),grad=jax.value_and_grad(objective,has_aux=True)(p,b)
        delta,state=opt.update(grad,state,p)
        delta['path_projection']*=6.
        return optax.apply_updates(p,delta),state,error

    rng=np.random.default_rng(SEED)
    sample=jax.device_put(batch(d,pools,np.random.default_rng(333),False))
    probe=jax.jit(objective)
    before=jax.device_get(probe(params,sample)[1]).tolist()
    history=[]
    for i in range(1,steps+1):
        params,state,err=update(params,state,jax.device_put(batch(d,pools,rng)))
        if i in (1,steps) or i%600==0:
            row={'step':i,'batch_mae':jax.device_get(err).tolist()}
            history.append(row)
            print(row,flush=True)
    after=jax.device_get(probe(params,sample)[1]).tolist()
    final=jax.device_get(params)
    changed=[k for k in final if not np.array_equal(initial[k],final[k])]
    if (not all(np.isfinite(v).all() for v in final.values()) or
        not {'pol/head/action/mean/kernel','pol/mlp/linear0/kernel','projection','path_projection'}<=set(changed)
        or any('stddev' in k for k in changed)):
        raise ValueError('Invalid weight update')
    weights=args.out/'actor.npz'
    with weights.open('xb') as f:
        np.savez_compressed(f,**final,**{'line/'+k:v for k,v in line.items()})
    meta=dict(pilot=args.pilot,updates=steps,batch=256,seed=SEED,platform=device.platform,
              device_kind=device.device_kind,jax=jax.__version__,optax=optax.__version__,
              memory_bytes=(device.memory_stats() or {}).get('peak_bytes_in_use'),
              base_sha256=WEIGHTS_SHA256,line_sha256=LINE,data_sha256=PIN,
              actor_sha256=digest(weights),changed=changed,history=history,training_probe_before=before,
              training_probe_after=after,rows=len(d['episode']),launch_rows=int(d['launch'].sum()),
              code={k:digest(Path(__file__).with_name(k)) for k in ['policy.py','fit.py','targets.py']})
    (args.out/'fit.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
    print('Actor training probe, steering and signed pedal:',before,after,flush=True)
    print('Saved',meta['actor_sha256'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('weights','line','data','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--pilot',action='store_true')
    fit(p.parse_args())

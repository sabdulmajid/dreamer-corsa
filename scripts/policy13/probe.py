"""Actor sensitivity on one recorded drive excluded from the new fit."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import portal
from corsa_env.env import CorsaEnv
from corsa_learning.common import agent_for,configuration
from corsa_learning.fit_visual_actor import extract
from corsa_learning.portable import load_policy
from corsa_learning.visual_actor import actor_input
from scripts.line12.labels import MANIFEST,MANIFEST_SHA,teacher,check,digest
from scripts.line12.net import predict,SHAPES
from scripts.line12.policy import combine
from scripts.line12.net import guidance
from .policy import features,unpack


def observe(args):
    portal.setup(ipv6=False)
    check(digest(MANIFEST)==MANIFEST_SHA,'Motion manifest')
    entry=json.loads(MANIFEST.read_bytes())['episodes'][0]
    check(entry['file']=='race01.npz','Reserved lap')
    d,_=teacher(args.motion,entry)
    with np.load(args.motion/'high-speed-data'/entry['file'],allow_pickle=False) as z:
        data=dict(image=z['image'],proprio=z['proprio'],is_first=np.arange(len(z['image']))==0,
                  action=np.vstack([z['action'],np.zeros((1,2),np.float32)]))
    cfg=configuration(SimpleNamespace(model='size1m',logdir=args.out.resolve().parent,
                      seed=367,platform='cpu',batch_size=8,batch_length=64))
    env=CorsaEnv(backend='mock')
    agent=agent_for(cfg,env)
    env.close()
    base=load_policy(agent,args.weights,baseline=True)
    cam=base.adapter['camera'].copy()
    kernel=np.array(jax.device_get(cam['w2']),copy=True)
    kernel[:,1]*=1.12
    cam['w2']=jax.device_put(kernel)
    lat,original,motion=extract(agent,[SimpleNamespace(data=data)],cam,367)
    actor=unpack(args.actor,base)
    subset=d['timed']&d['valid'].all(1)&(d['longitudinal']>0.).all(1)
    native=nj.pure(lambda x: agent.model.pol(x,bdims=1)['action'].pred().astype(jnp.float32))

    @jax.jit
    def step(p,q,latent,old,crop,proprio,projection):
        local=predict({k:q['line/'+k] for k in SHAPES},crop)
        guide=combine(old,guidance(local,proprio[:,0]),.4)
        def read(params,x):
            return native(params,x,seed=0,create=False,modify=False)[1]
        default=read(p,actor_input(latent,old,proprio,projection))
        frozen=read(p,actor_input(latent,guide,proprio,projection))
        after=read(q,features(latent,old,local,proprio,jnp.zeros_like(proprio[:,0],dtype=bool),
                               q['projection'],q['path_projection']))
        return jnp.stack([default,frozen,after],axis=1)

    def run(m):
        chunks=[]
        for i in range(0,len(lat),128):
            ids=np.minimum(np.arange(i,i+128),len(lat)-1)
            inputs=jax.device_put((lat[ids],original[ids],d['crop'][ids],m[ids]))
            chunks.append(jax.device_get(step(agent.policy_params,actor,*inputs,base.adapter['projection'])))
        return np.concatenate(chunks)[:len(lat)][subset]
    real=run(motion)
    high=motion.copy()
    high[:,0]+=8.
    faster=run(high)
    left=motion.copy()
    left[:,1]-=.4
    right=motion.copy()
    right[:,1]+=.4
    correct=run(right)[:,:,0]<run(left)[:,:,0]
    teacher_actions=d['action'][subset]
    result=dict(scope='Motion 01, timed rows with valid labels. This changes policy inputs only. All histories use the recorded preceding controls. A sensitivity check cannot establish successful driving.',
                actor_sha256=digest(args.actor),lap_sha256=entry['sha256'],observations=int(subset.sum()),drivers={})
    for i,k in enumerate(('original','camera40','refit')):
        a=real[:,i]
        b=faster[:,i]
        result['drivers'][k]=dict(action_mae=np.abs(a-teacher_actions).mean(0).tolist(),
            brake_fraction=float(np.mean(a[:,1]<-.05)),brake_at_plus8=float(np.mean(b[:,1]<-.05)),
            less_pedal_at_plus8=float(np.mean(b[:,1]<a[:,1])),
            steer_against_yaw_fraction=float(np.mean(correct[:,i])))
    with args.out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('actor','weights','motion','out'):p.add_argument('--'+n,type=Path,required=True)
    observe(p.parse_args())

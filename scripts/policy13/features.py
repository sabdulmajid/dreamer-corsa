"""Rebuild Dreamer histories on the training recordings only."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import jax
import numpy as np
import portal
from corsa_env.env import CorsaEnv
from corsa_learning.common import agent_for, configuration
from corsa_learning.fit_visual_actor import extract
from corsa_learning.portable import load_policy
from scripts.line12.fit import DATA, digest
from scripts.line12.labels import check
from scripts.line12.fusion import calibration
from scripts.line12.net import predict
from scripts.line12.policy import read_model
from scripts.guidance8.camera import EdgeGate, support
from scripts.transfer6.camera import estimate

META = dict(train='437eb033329aa65b11c909e22075bc38c6473a62073cabd8688daaffa52caaf9',
            recover='2e87fd89102cb7e031f9ac759eb9d6069240f5e4056da5de1482d41b685384f8',
            roads='273bd5bcb0e25d83da53f2581d4d2f4b0af2bd71144f1b02644516b73fa5a32d')
LINE = '05479d0841cba658c037c2ffbf7ee4b633106184b1a2790ba64c3ca35dafd7c2'


def source(root, name, meta, ep):
    if name=='train':
        entry=meta['episodes'][ep-2]
        return root/'pace/high-speed-data'/entry['file'], entry['sha256']
    if name=='roads':
        sub,h=meta['sources'][ep-30]
        p=root/sub/'audit.json'
        check(digest(p)==h,'Incorrect TRAIN run')
        return p.parent/'trajectory.npz',json.loads(p.read_bytes())['raw_trajectory_sha256']
    entry=meta['episodes'][ep-10]
    folder=root/('smooth11/local' if ep<14 else 'wat-smooth/live')
    return folder/f"{entry['policy_seed']}-{entry['arm']}"/'inputs.npz',entry['inputs_sha256']


def collect(args):
    parts=[]
    def episodes():
        for name,h in DATA.items():
            root=args.root
            file=root/'line-data'/(name+'.npz')
            meta=file.with_suffix('.json')
            check(digest(file)==h and digest(meta)==META[name],'Wrong training split')
            record=json.loads(meta.read_bytes())
            with np.load(file,allow_pickle=False) as z:
                group={k:z[k] for k in z.files}
            for ep in np.unique(group['episode']):
                idx=group['episode']==ep
                d={k:x[idx] for k,x in group.items()}
                original,sha=source(root,name,record,int(ep))
                check(digest(original)==sha,'Recording changed')
                n=len(d['action'])
                with np.load(original,allow_pickle=False) as z:
                    img=z['image'][:n+1]
                check(np.array_equal(d['crop'],img[:-1,12:36]),'Off-by-one camera')
                if args.pilot:
                    n=128
                    d={k:x[:n] for k,x in d.items()}
                    img=img[:n+1]
                gate=EdgeGate()
                d['edges']=np.array([gate.update(v) for v in support(img[:-1])])
                d['edge_camera']=estimate(img[:-1],calibration())
                crop=d.pop('crop')
                d['line_camera']=np.concatenate([jax.device_get(view(line,jax.device_put(crop[np.minimum(np.arange(i,i+256),n-1)])))
                                                  for i in range(0,n,256)])[:n]
                parts.append(d)
                print('Episode',int(ep),n,gate.stats(),flush=True)
                yield SimpleNamespace(data=dict(image=img,is_first=np.arange(n+1)==0,
                      action=np.vstack([d['action'],np.zeros((1,2),np.float32)]),
                      proprio=np.vstack([d['proprio'],np.zeros((1,2),np.float32)])))
                if args.pilot:break

    portal.setup(ipv6=False)
    check(digest(args.line)==LINE,'Incorrect line checkpoint')
    cfg=configuration(SimpleNamespace(model='size1m',logdir=args.out.resolve().parent,
                      seed=367,platform='cpu',batch_size=8,batch_length=64))
    env=CorsaEnv(backend='mock')
    agent=agent_for(cfg,env)
    env.close()
    base=load_policy(agent,args.weights,baseline=True)
    camera=base.adapter['camera'].copy()
    kernel=np.array(jax.device_get(camera['w2']),copy=True)
    kernel[:,1]*=1.12
    camera['w2']=jax.device_put(kernel)
    line=jax.device_put(read_model(args.line))
    view=jax.jit(predict)
    lat,old,mot=extract(agent,episodes(),camera,seed=367)
    d={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    check(np.array_equal(mot,d['proprio']) and len(mot)==len(lat)==len(old),'Misaligned features')
    keep=d['valid'].all(1)&(d['longitudinal']>0).all(1)&(d['timed']|(d['speed']>24.))
    # Preserve the launch examples separately. They are valid controls for the actor.
    launch=~d['timed']&(d['speed']<=24.)&d['valid'].all(1)&(d['longitudinal']>0).all(1)
    check(args.pilot or keep.sum()==51257,'Training count')
    d.update(latent=lat,original=old,launch=launch)
    check(all(np.isfinite(x).all() for x in d.values()),'Nonfinite features')
    with args.out.open('xb') as f:np.savez_compressed(f,**{k:v[keep|launch] for k,v in d.items()})
    print('Training',keep.sum(),'launch',launch.sum(),args.out.stat().st_size,digest(args.out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','weights','line','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--pilot',action='store_true')
    collect(p.parse_args())

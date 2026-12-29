"""Fine-tune the LC26 camera to estimate local expert path and speed."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from corsa_learning.visual_actor import road_features
from .net import initialize, predict, SCALE, PARITY

PIN = '78460e15763b0c5a7954765cbc59cfd81a2a22dd68bf46538a033986acf5fd12'
DATA = {
    'train': '2343fd61ace811e1e8fa73f9db9dd3df3b044ca5844495de1eca5dddc38fa710',
    'recover': '32b2ea2e2a5a9fffd9d715b2ddf62229aa5a1b744056e3145f8343b5cde10707',
    'roads': '3a3f2153ed0d6c8f32480d5bd10ecbd36ede139d9b8bbd7d892633cb660d07b2',
}


def digest(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def targets(data):
    # Expert speed aligned to the view, including an 8 m preview of braking.
    # Give the actor a small speed error while accelerating to sustain throttle.
    v = data['speed']
    preview = data['lookahead_speed'][:,0] - v
    error = np.clip(data['lateral_offset'], -8., 8.)
    target = v + np.clip(.80*preview,-5.,2.) + 1.0
    # Ease off when the student is far from the demonstrated racing line.
    target -= .85*np.maximum(abs(error)-1.,0.)
    target = np.clip(target,15.,85.)
    return np.column_stack((data['bend'],target-20.,data['line'],error)).astype(np.float32)


def dataset(root):
    groups, parts, counts = [], [], {}
    start = 0
    for name,sha in DATA.items():
        path = root/(name+'.npz')
        if digest(path)!=sha:
            raise ValueError(f'Unverified training data {name}')
        with np.load(path,allow_pickle=False) as data:
            valid = data['valid'].all(1) & (data['longitudinal'] > 0).all(1)
            # Do not teach the car to copy slow launches on the run-up.
            valid &= data['timed'] | (data['speed']>24.)
            x = data['crop'][valid]
            y = targets(data)[valid]
            if x.dtype!=np.uint8 or x.shape[1:]!=(24,64,3) or not np.isfinite(y).all():
                raise ValueError('Invalid frames or labels')
            counts[name] = len(x)
            groups.append(np.arange(start,start+len(x)))
            parts.append((x,y))
            start += len(x)
    x,y = [np.concatenate(a) for a in zip(*parts)]
    return x,y,groups,counts


def training(args):
    t0 = time.monotonic()
    device = jax.devices()[0]
    if args.gpu and device.platform!='gpu':
        raise RuntimeError('GPU was required')
    print(device, jax.__version__, optax.__version__,flush=True)
    if digest(args.weights)!=PIN or args.updates < 4:
        raise ValueError('Incorrect initial model or update count')
    args.output.mkdir(parents=True,exist_ok=False)
    x,y,groups,counts = dataset(args.data)
    print(counts,flush=True)
    with np.load(args.weights,allow_pickle=False) as archive:
        params = jax.device_put(initialize(archive,args.seed))
    rng = np.random.default_rng(args.seed)
    tight = np.flatnonzero((y[:,1]<9.) & (abs(y[:,0])>1.))
    scale = np.asarray(SCALE,np.float32)
    parity = np.asarray(PARITY,np.float32)
    schedule = optax.warmup_cosine_decay_schedule(2e-5, .00042, min(80,args.updates//4),
                                                args.updates, 2e-5)
    opt = optax.chain(optax.clip_by_global_norm(3.), optax.adamw(schedule))
    state = opt.init(params)

    def loss(theta, frames, truth):
        e = road_features(theta,frames) - truth
        cost = jnp.sqrt(.0025+jnp.square(e))
        return (cost*jnp.asarray([.65,1.25,.40,.65,.85,.35])).sum(-1).mean()

    @jax.jit
    def step(theta, state, frames, truth):
        value,grad = jax.value_and_grad(loss)(theta,frames,truth)
        updates,state = opt.update(grad,state,theta)
        return optax.apply_updates(theta,updates),state,value

    # These fixed samples measure training fit only. Closed-loop tracks test transfer.
    probe = jax.jit(predict)
    def errors(theta):
        stats = {}
        for group, name in zip(groups, DATA, strict=True):
            idx = group[np.linspace(0,len(group)-1,512,dtype=int)]
            pred = np.concatenate([np.asarray(probe(theta,x[ii])) for ii in np.split(idx,8)])
            stats[name] = np.abs(pred-y[idx]).mean(0).tolist()
        return stats

    before = errors(params)
    history = []
    t1 = time.monotonic()
    for i in range(1,args.updates+1):
        idx = np.concatenate([rng.choice(group,n) for group,n in
                              zip([*groups,tight],(20,22,16,6),strict=True)])
        frames, truth = x[idx], y[idx]/scale
        flip = rng.random(len(idx)) < .5
        frames[flip] = frames[flip,:,::-1].copy()
        truth[flip] *= parity
        # Small exposure perturbations leave the geometry of an image intact.
        exposure = rng.uniform(.96,1.04,(len(idx),1,1,1)).astype(np.float32)
        frames = np.clip(np.rint(frames*exposure),0,255).astype(np.uint8)
        params,state,value = step(params,state,frames,truth)
        if i in (1,args.updates) or i%500==0:
            loss_value = float(value)
            if not np.isfinite(loss_value):
                raise ValueError('Nonfinite loss')
            history.append(dict(update=i,loss=loss_value,seconds=time.monotonic()-t1))
            print(history[-1],flush=True)
    after = errors(params)
    for w in params.values():
        if not np.isfinite(np.asarray(w)).all() or w.device.platform!=device.platform:
            raise ValueError('Device or weight error')
    model = args.output/'line.npz'
    with model.open('xb') as f:
        np.savez(f,**jax.device_get(params))
    stats = device.memory_stats() or {}
    record = dict(device=str(device), platform=device.platform, device_kind=device.device_kind,
                  jax=jax.__version__, optax=optax.__version__, gpu_peak_bytes=stats.get('peak_bytes_in_use'),
                  seed=args.seed, pilot=args.pilot, updates=args.updates, batch=64, counts=counts,
                  data_sha256=DATA, base_sha256=PIN, line_sha256=digest(model),
                  code={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('net.py')]},
                  output_order=['bend_100_per_m','speed_mps','right_8m','right_16m','right_32m','offset_m'],
                  before_train_mae=before, after_train_mae=after, history=history,
                  seconds=time.monotonic()-t0)
    with (args.output/'fit.json').open('x') as f:
        json.dump(record,f,indent=2,allow_nan=False)
    print(record['line_sha256'],record['gpu_peak_bytes'],record['seconds'],after,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data','output','weights'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--updates',type=int,default=4000)
    parser.add_argument('--seed',type=int,default=367)
    parser.add_argument('--gpu',action='store_true')
    parser.add_argument('--pilot',action='store_true')
    training(parser.parse_args())

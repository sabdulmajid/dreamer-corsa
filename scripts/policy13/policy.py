"""One LC26 actor for both road appearances, with the released pixel-based gate."""
import numpy as np
import jax
import jax.numpy as jnp
import ninjax as nj
from corsa_learning.visual_actor import actor_input, camera
from scripts.guidance8.camera import EdgeGate, support
from scripts.transfer6.camera import estimate
from scripts.line12.fusion import calibration, fuse
from scripts.line12.net import SHAPES, predict, guidance
from scripts.line12.policy import combine

WIDTH = 11


def cues(original, local, motion, use_edges):
    """Both auxiliary measurements and speed feedback use onboard signals only."""
    v,yaw=motion.T
    path=guidance(local,v)
    # The edge estimate is more reliable when both shoulders are visible.
    guide=jnp.where(use_edges[:,None],fuse(original,path,.15),combine(original,path,.40))
    k=path[:,0]
    residual=(local[:,1]+20.-v)
    extra=jnp.stack([local[:,0], k, local[:,2], local[:,3]*.5,
                     local[:,4]*.25, local[:,5]*.5, residual*.2,
                     (original[:,1]+20.-v)*.2, (k*.01*v-yaw)*2.,
                     abs(yaw), abs(k*.01*v-yaw)],-1)
    extra=jnp.clip(extra,-3.,3.)*jnp.where(use_edges[:,None],.15,1.)
    return guide,extra


def features(latent, original, local, motion, use_edges, projection, path_projection):
    guide,extra=cues(original,local,motion,use_edges)
    return actor_input(latent,guide,motion,projection)+extra@path_projection


def unpack(path,policy):
    shapes={k:v.shape for k,v in policy.agent.policy_params.items() if k.startswith('pol/')}
    shapes.update({'projection':(6,640),'path_projection':(WIDTH,640)})
    shapes.update({'line/'+k:s for k,s in SHAPES.items()})
    with np.load(path,allow_pickle=False) as d:
        if sorted(d.files)!=sorted(shapes):
            raise ValueError('Wrong policy keys')
        arrays={k:d[k] for k in shapes}
    for k,s in shapes.items():
        if arrays[k].shape!=s or arrays[k].dtype!=np.float32 or not np.isfinite(arrays[k]).all():
            raise ValueError('Invalid actor array '+k)
    return jax.device_put(arrays)


def install(policy,path,mix):
    """Blend two learned action means. Only the issued action enters the next state."""
    if not 0 < mix <= 1:
        raise ValueError('Expected an actor weight in (0, 1]')
    params=unpack(path,policy)
    cal=calibration()
    model=policy.agent.model
    native=nj.pure(lambda x:model.pol(x,bdims=1)['action'].pred().astype(jnp.float32))

    @jax.jit
    def infer(frozen,trained,state,extra,edges,gate):
        weights,images,motion=extra
        original=jnp.where(gate[:,None],edges,camera(weights['camera'],images))
        local=predict({k:trained['line/'+k] for k in SHAPES},images[:,12:36])
        # Use the same posterior for both trained actors.
        latent=model.feat2tensor(state)
        x=features(latent,original,local,motion,gate,trained['projection'],trained['path_projection'])
        estimate=native(trained,x,seed=0,create=False,modify=False)[1]
        if mix==1.:
            return estimate
        prior=actor_input(latent,original,motion,weights['projection'])
        baseline=native(frozen,prior,seed=0,create=False,modify=False)[1]
        return (1.-mix)*baseline+mix*estimate

    class Driver:
        def __init__(self):
            self.gate=EdgeGate()

        def mean(self,frozen,state,extra):
            images=np.asarray(jax.device_get(extra[1]))
            use=self.gate.update(float(support(images)[0]))
            edges=estimate(images,cal) if use else np.zeros((1,2),np.float32)
            return infer(frozen,params,state,extra,jax.device_put(edges),
                         jax.device_put(np.array([use])))

        def __call__(self,carry,obs):
            if obs['image'].shape!=(1,64,64,3):
                raise ValueError('Expected one 64x64 image')
            if obs['is_first'][0]:
                self.gate=EdgeGate()
            return policy(carry,obs)

        def stats(self):
            return self.gate.stats()

    result=Driver()
    policy.mean=result.mean
    return result

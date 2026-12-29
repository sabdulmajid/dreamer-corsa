"""Tests of the only inputs to the trained action head."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import jax.numpy as jnp
import numpy as np

from .policy import WIDTH,cues,features,unpack
from scripts.line12.net import SHAPES
from scripts.line12.policy import combine
from scripts.line12.net import guidance


class TestPolicy(unittest.TestCase):
    def setUp(self):
        self.old=jnp.array([[.5,32.],[-.4,10.]])
        self.line=jnp.array([[.2,20.,.2,1.,1.5,.2],[-.3,27.,-.1,-.7,-1.,.5]])
        self.motion=jnp.array([[46.,.2],[22.,-.03]])
        self.gate=jnp.array([False,True])

    def test_edge_and_racing_inputs(self):
        guide,extra=cues(self.old,self.line,self.motion,self.gate)
        self.assertEqual(extra.shape,(2,WIDTH))
        exp=combine(self.old,guidance(self.line,self.motion[:,0]),.40)
        np.testing.assert_allclose(guide[0],exp[0])
        self.assertLessEqual(float(abs(guide[1,0]-self.old[1,0])),.15001)
        self.assertLessEqual(float(abs(guide[1,1]-self.old[1,1])),.75001)
        self.assertLessEqual(float(abs(extra[1]).max()),.45001)

    def test_memory_and_new_camera_reach_actor(self):
        # Controlled projections isolate the extra path inputs and the latent.
        latent=jnp.ones((2,640))
        proj=jnp.zeros((6,640))
        def read(h,y):
            return np.array(features(h,self.old,y,self.motion,self.gate,proj,jnp.eye(WIDTH,640)))
        baseline=read(latent,self.line)
        self.assertFalse(np.array_equal(baseline,read(-latent,self.line)))
        other=read(latent,self.line.at[:,4].set(3.))
        self.assertTrue((abs(other[:,4]-baseline[:,4])>.01).all())

    def test_reject_metadata_and_invalid_weights(self):
        policy=SimpleNamespace(agent=SimpleNamespace(policy_params={}))
        z={'projection':np.zeros((6,640),np.float32),'path_projection':np.zeros((WIDTH,640),np.float32)}
        z.update({'line/'+k:np.zeros(s,np.float32) for k,s in SHAPES.items()})
        with tempfile.TemporaryDirectory() as tmp:
            name=Path(tmp)/'model.npz'
            np.savez(name,**z,track_distance=np.array([42.]))
            with self.assertRaises(ValueError):
                unpack(name,policy)
            z['projection'][0,0]=np.nan
            np.savez(name,**z)
            with self.assertRaises(ValueError):
                unpack(name,policy)


if __name__=='__main__':unittest.main()

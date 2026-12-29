"""Tests for supervision and camera inference. No simulator access."""
import tempfile
import unittest
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .fit import targets
from .net import guidance, predict, PARITY, SHAPES
from .policy import combine, read_model


class TestLineCamera(unittest.TestCase):
    def test_correct_before_actor(self):
        y = np.array([[0,30,0,1,0,0],[0,30,0,-1,0,0]],np.float32)
        speed = jnp.array([30.,30.])
        result = np.asarray(guidance(y,speed))
        self.assertGreater(result[0,0],0)
        self.assertEqual(result[0,0],-result[1,0])
        np.testing.assert_equal(result[:,1],[30.,30.])

    def test_path_horizon(self):
        y = np.array([[0,10,1,0,-2,0],[0,10,1,0,-2,0]],np.float32)
        value = guidance(y,jnp.array([8.,80.]))
        self.assertGreater(float(value[0,0]),0.)
        self.assertLess(float(value[1,0]),0.)

    def test_reflection(self):
        rng = np.random.default_rng(21)
        parameters = {k:rng.normal(0,.06,shape).astype(np.float32) for k,shape in SHAPES.items()}
        crop = rng.integers(0,256,(3,24,64,3),dtype=np.uint8)
        np.testing.assert_allclose(predict(parameters,crop)*np.array(PARITY),
                                   predict(parameters,crop[:,:,::-1]),atol=1e-6)

    def test_profile_has_no_centreline_cap(self):
        row = dict(speed=np.float32([55,55,55]),lookahead_speed=np.float32([[55],[45],[55]]),
                   lateral_offset=np.float32([0,0,-4]),line=np.zeros((3,3)),bend=np.ones(3))
        y = targets(row)
        self.assertEqual(y[0,1]+20,56.)
        self.assertLess(y[1,1], y[0,1])
        self.assertLess(y[2,1], y[0,1])

    def test_old_speed_contribution_is_bounded(self):
        old, line = jnp.array([[2.,65.]]),jnp.array([[0.,15.]])
        np.testing.assert_allclose(combine(old,line,.4),[[1.2,17.4]],atol=1e-5)
        np.testing.assert_equal(np.asarray(combine(old,line,1.)),np.asarray(line))

    def test_reject_unexpected_parameters(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'bad.npz'
            np.savez(path,**{k:np.zeros(shape,np.float32) for k,shape in SHAPES.items()},
                     progress=np.arange(3))
            with self.assertRaises(ValueError):
                read_model(path)

    def test_edge_experiment_bounds_corrections(self):
        from .fusion import fuse
        edge = jnp.array([[1., 0.], [-1., 10.], [0., 1.]])
        learned = jnp.array([[12., -20.], [-12., 50.], [.5, 2.]])
        np.testing.assert_array_equal(np.asarray(fuse(edge, learned, 0.)), np.asarray(edge))
        np.testing.assert_allclose(fuse(edge, learned, .15),
                                   [[1.15, -.75], [-1.15, 10.75], [.075, 1.15]], atol=1e-6)

"""Tests for sigpy.mri.rf.shim (RF shim design + init weights)."""
import numpy as np
import numpy.testing as npt

import sigpy.mri.sim as sim
from sigpy.mri.rf import shim


class _Mat:
    """Minimal wrapper exposing a matrix as ``.mat`` (as Ptx linops do)."""

    def __init__(self, arr):
        self.mat = arr


class _PtxLike:
    """Duck-typed stand-in for a pTx spatial-explicit linop."""

    repr_str = "pTx spatial explicit"
    linops = [None, _Mat(np.eye(4))]


def test_calc_shims_shape_and_finite():
    roi = np.ones((4, 4))
    sens = sim.birdcage_maps([4, 4, 4])
    x0 = np.ones((4, 1), dtype=np.complex128)
    w = shim.calc_shims(roi, sens, x0, dt=4e-6, lamb=0, max_iter=5)
    assert w.shape == (4, 1)
    assert np.all(np.isfinite(w))


def test_calc_shims_regularized():
    roi = np.ones((4, 4))
    sens = sim.birdcage_maps([4, 4, 4])
    x0 = np.ones((4, 1), dtype=np.complex128)
    w = shim.calc_shims(roi, sens, x0, dt=4e-6, lamb=1e-3, max_iter=5)
    assert w.shape == (4, 1)
    assert np.all(np.isfinite(w))


def test_init_optimal_spectral_matrix():
    A = np.random.randn(16, 4) + 1j * np.random.randn(16, 4)
    sens = np.random.randn(4, 4) + 1j * np.random.randn(4, 4)
    w = shim.init_optimal_spectral(A, sens, preproc=False)
    assert w.shape == (4, 1)
    assert np.all(np.isfinite(w))


def test_init_optimal_spectral_ptxlike():
    sens = np.ones((4, 4))
    w = shim.init_optimal_spectral(_PtxLike(), sens, preproc=False)
    assert w.shape == (4, 1)
    assert np.all(np.isfinite(w))

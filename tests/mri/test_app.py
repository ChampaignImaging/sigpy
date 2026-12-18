import numpy as np
import numpy.testing as npt
import pytest

import sigpy as sp
from sigpy.mri import app, sim

SENSE_SOLVERS = [
    "ConjugateGradient",
    "GradientMethod",
    "PrimalDualHybridGradient",
    "ADMM",
]
COIL_BATCH_SIZES = [None, 1, 2, 3]
L1WAVELET_SOLVERS = ["GradientMethod", "PrimalDualHybridGradient", "ADMM"]
TV_SOLVERS = ["PrimalDualHybridGradient", "ADMM"]


def shepp_logan_setup():
    img_shape = [6, 6]
    mps_shape = [4, 6, 6]

    img = sp.shepp_logan(img_shape)
    mps = sim.birdcage_maps(mps_shape)

    mask = np.zeros(img_shape)
    mask[:, ::2] = 1

    ksp = mask * sp.fft(mps * img, axes=[-2, -1])
    return img, mps, ksp


@pytest.mark.parametrize("solver", SENSE_SOLVERS)
@pytest.mark.parametrize("coil_batch_size", COIL_BATCH_SIZES)
def test_shepp_logan_SenseRecon(solver, coil_batch_size):
    img, mps, ksp = shepp_logan_setup()
    lamda = 0

    img_rec = app.SenseRecon(
        ksp,
        mps,
        lamda,
        solver=solver,
        coil_batch_size=coil_batch_size,
        show_pbar=False,
    ).run()
    npt.assert_allclose(img, img_rec, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("solver", SENSE_SOLVERS)
def test_shepp_logan_SenseRecon_with_comm(solver):
    pytest.importorskip("mpi4py")

    img, mps, ksp = shepp_logan_setup()
    lamda = 0
    comm = sp.Communicator()
    ksp = ksp[comm.rank :: comm.size]
    mps = mps[comm.rank :: comm.size]

    img_rec = app.SenseRecon(
        ksp,
        mps,
        lamda,
        comm=comm,
        solver=solver,
        show_pbar=False,
    ).run()
    npt.assert_allclose(img, img_rec, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("solver", L1WAVELET_SOLVERS)
def test_shepp_logan_L1WaveletRecon(solver):
    img, mps, ksp = shepp_logan_setup()
    lamda = 0

    img_rec = app.L1WaveletRecon(
        ksp, mps, lamda, solver=solver, show_pbar=False
    ).run()
    npt.assert_allclose(img, img_rec, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("solver", TV_SOLVERS)
def test_shepp_logan_TotalVariationRecon(solver):
    img, mps, ksp = shepp_logan_setup()
    lamda = 0

    img_rec = app.TotalVariationRecon(
        ksp,
        mps,
        lamda,
        solver=solver,
        max_iter=1000,
        show_pbar=False,
    ).run()

    npt.assert_allclose(img, img_rec, atol=1e-2, rtol=1e-2)


def test_ones_JsenseRecon():
    img_shape = [6, 6]
    mps_shape = [4, 6, 6]

    img = np.ones(img_shape, dtype=np.complex128)
    mps = sim.birdcage_maps(mps_shape)
    ksp = sp.fft(mps * img, axes=[-2, -1])

    _app = app.JsenseRecon(
        ksp, mps_ker_width=6, ksp_calib_width=6, show_pbar=False
    )
    mps_rec = _app.run()

    npt.assert_allclose(mps, mps_rec, atol=1e-2, rtol=1e-2)


def test_espirit_maps():
    # 2D
    mps_shape = [8, 16, 16]
    mps = sim.birdcage_maps(mps_shape)
    ksp = sp.fft(mps, axes=[-1, -2])
    mps_rec = app.EspiritCalib(ksp, show_pbar=False).run()

    np.testing.assert_allclose(
        np.abs(mps)[:, 4:-4, 4:-4],
        np.abs(mps_rec[:, 4:-4, 4:-4]),
        rtol=1e-2,
        atol=1e-2,
    )

    # 3D
    mps_shape = [8, 16, 16, 16]
    mps = sim.birdcage_maps(mps_shape)
    ksp = sp.fft(mps, axes=[-1, -2, -3])
    mps_rec = app.EspiritCalib(ksp, show_pbar=False).run()

    np.testing.assert_allclose(
        np.abs(mps)[:, 4:-4, 4:-4, 4:-4],
        np.abs(mps_rec[:, 4:-4, 4:-4, 4:-4]),
        rtol=1e-2,
        atol=1e-2,
    )


def test_espirit_maps_eig():
    # 2D
    mps_shape = [8, 16, 16]
    mps = sim.birdcage_maps(mps_shape)
    ksp = sp.fft(mps, axes=[-1, -2])
    mps_rec, eig_val = app.EspiritCalib(
        ksp, output_eigenvalue=True, show_pbar=False
    ).run()

    np.testing.assert_allclose(eig_val, 1, rtol=0.01, atol=0.01)

    # 3D
    mps_shape = [8, 16, 16, 16]
    mps = sim.birdcage_maps(mps_shape)
    ksp = sp.fft(mps, axes=[-1, -2, -3])
    mps_rec, eig_val = app.EspiritCalib(
        ksp, output_eigenvalue=True, show_pbar=False
    ).run()

    np.testing.assert_allclose(eig_val, 1, rtol=0.01, atol=0.01)

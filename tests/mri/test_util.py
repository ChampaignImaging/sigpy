"""Tests for sigpy.mri.util (covariance/whitening, time-segment off-resonance)."""
import numpy as np
import numpy.testing as npt

import sigpy as sp
from sigpy.mri import util


def test_get_cov():
    num_coils, n = 3, 200
    noise = (np.random.randn(num_coils, n) + 1j * np.random.randn(num_coils, n))
    cov = util.get_cov(noise)
    assert cov.shape == (num_coils, num_coils)

    # cov = X X^H with X mean-centered along the samples axis
    X = noise - np.mean(noise, axis=-1, keepdims=True)
    npt.assert_allclose(cov, X @ X.T.conjugate(), atol=1e-6)


def test_get_cov_real():
    noise = np.array([[1.0, 2.0], [3.0, 4.0]])
    cov = util.get_cov(noise)
    npt.assert_allclose(cov, [[0.5, 0.5], [0.5, 0.5]], atol=1e-6)


def test_whiten():
    num_coils, n = 3, 50
    ksp = np.random.randn(num_coils, n) + 1j * np.random.randn(num_coils, n)
    cov = np.eye(num_coils, dtype=np.complex128)
    ksp_w = util.whiten(ksp, cov)
    npt.assert_allclose(ksp_w, ksp, atol=1e-6)

    # non-trivial SPD cov -> ksp_w = inv(cholesky(cov)) @ ksp
    A = np.random.randn(num_coils, num_coils)
    cov = A @ A.T.conjugate() + num_coils * np.eye(num_coils)
    ksp_w = util.whiten(ksp, cov)
    L = np.linalg.cholesky(cov)
    expected = np.linalg.solve(L, ksp.reshape(num_coils, -1)).reshape(ksp.shape)
    npt.assert_allclose(ksp_w, expected, atol=1e-6)


def _tseg_setup(dim=8):
    y, x = np.mgrid[:dim, :dim]
    d = np.sqrt(x * x + y * y)
    sigma, mu, a = 2, 0.25, 400
    b0 = a * np.exp(-((d - mu) ** 2 / (2.0 * sigma**2)))
    coord = np.stack([np.ravel(y - dim / 2), np.ravel(x - dim / 2)], axis=1)
    coord = coord.astype(np.float64)
    T = coord.shape[0] * 4e-6
    b, ct = util.tseg_off_res_b_ct(b0=b0, bins=10, lseg=1, dt=4e-6, T=T)
    return b0, coord, b, ct


def test_apply_tseg_fwd():
    b0, coord, b, ct = _tseg_setup()
    array_in = np.ones((8, 8)) + 0j
    out = util.apply_tseg(array_in, coord, b, ct, fwd=True)
    assert out.shape == (coord.shape[0], 1)
    assert np.all(np.isfinite(out))


def test_apply_tseg_backward():
    b0, coord, b, ct = _tseg_setup()
    array_in = np.ones((8, 8)) + 0j
    out = util.apply_tseg(array_in, coord, b, ct, fwd=False)
    assert out.shape == (coord.shape[0], 1)
    assert np.all(np.isfinite(out))


def test_apply_tseg_roundtrip():
    # lseg=1 forward: out = b[:,0] * nufft(reshape(ct[:,0]*img, (d,d)), coord*20)
    b0, coord, b, ct = _tseg_setup()
    dim = 8
    img = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)

    out = util.apply_tseg(img, coord, b, ct, fwd=True)
    ctd = np.reshape(ct[:, 0] * img.flatten(), (dim, dim))
    expected = b[:, 0] * sp.fourier.nufft(ctd, coord * 20)
    npt.assert_allclose(out, np.expand_dims(expected, 1), atol=1e-6)


def test_apply_tseg_backward_differs_from_forward():
    # backward conjugates ct and b, so the outputs should differ.
    b0, coord, b, ct = _tseg_setup()
    img = np.random.randn(8, 8) + 1j * np.random.randn(8, 8)
    fwd = util.apply_tseg(img, coord, b, ct, fwd=True)
    back = util.apply_tseg(img, coord, b, ct, fwd=False)
    assert fwd.shape == back.shape == (coord.shape[0], 1)
    npt.assert_raises(
        AssertionError, npt.assert_allclose, fwd, back, atol=1e-6
    )

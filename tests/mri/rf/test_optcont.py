"""Tests for sigpy.mri.rf.optcont (Bloch simulation + derivative)."""
import numpy as np
import numpy.testing as npt

from sigpy.mri.rf import optcont


def _rf():
    return np.linspace(0.1, 1.0, 8)


def _g1d():
    return np.linspace(0.0, 0.1, 8)


def _x1d():
    return np.arange(5.0)


def _g2d():
    return np.random.randn(8, 2) * 0.01  # [Nt, Ndim]


def _x2d():
    return np.stack(
        np.meshgrid(np.arange(3.0), np.arange(3.0)), -1
    ).reshape(-1, 2)


def test_blochsim_1d_unitarity():
    rf = _rf()
    x = _x1d()
    g = _g1d()
    a, b = optcont.blochsim(rf, x, g)
    assert a.shape == b.shape == (x.size,)
    # lossless rotation: |a|^2 + |b|^2 == 1
    npt.assert_allclose(np.abs(a) ** 2 + np.abs(b) ** 2, 1, atol=1e-6)


def test_blochsim_2d():
    rf = _rf()
    x = _x2d()
    g = _g2d()  # [Nt, Ndim]
    a, b = optcont.blochsim(rf, x, g)
    assert a.shape == b.shape == (x.shape[0],)
    npt.assert_allclose(np.abs(a) ** 2 + np.abs(b) ** 2, 1, atol=1e-6)


def test_blochsim_zero_rf():
    # No RF / no gradient -> pure identity rotation (a=1, b=0).
    rf = np.zeros(8)
    x = _x1d()
    a, b = optcont.blochsim(rf, x, np.zeros(8))
    npt.assert_allclose(a, np.ones(x.size), atol=1e-6)
    npt.assert_allclose(b, np.zeros(x.size), atol=1e-6)


def test_deriv_1d_auxa_none():
    rf = _rf()
    x = _x1d()
    g = _g1d()
    a, b = optcont.blochsim(rf, x, g)
    drf = optcont.deriv(rf, x, g, None, b, a, b)
    assert drf.shape == rf.shape
    assert np.all(np.isfinite(drf))


def test_deriv_1d_auxa_set():
    rf = _rf()
    x = _x1d()
    g = _g1d()
    a, b = optcont.blochsim(rf, x, g)
    auxa = np.ones_like(a)
    drf = optcont.deriv(rf, x, g, auxa, b, a, b)
    assert drf.shape == rf.shape
    assert np.all(np.isfinite(drf))


def test_deriv_2d():
    rf = _rf()
    x = _x2d()
    g = _g2d()
    a, b = optcont.blochsim(rf, x, g)
    drf = optcont.deriv(rf, x, g, None, b, a, b)
    assert drf.shape == rf.shape
    assert np.all(np.isfinite(drf))

import numpy as np
import numpy.testing as npt

import sigpy.mri.rf as rf


def test_abrm():
    #  also provides testing of SLR excitation. Check ex profile sim.
    tb = 8
    N = 128
    d1 = 0.01
    d2 = 0.01
    ptype = "ex"
    ftype = "ls"

    pulse = rf.slr.dzrf(N, tb, ptype, ftype, d1, d2, False)
    [a, b] = rf.sim.abrm(pulse, np.arange(-2 * tb, 2 * tb, 0.01), True)
    Mxy = 2 * np.multiply(np.conj(a), b)

    pts = np.array(
        [
            Mxy[int(len(Mxy) / 2 - len(Mxy) / 3)],
            Mxy[int(len(Mxy) / 2)],
            Mxy[int(len(Mxy) / 2 + len(Mxy) / 3)],
        ]
    )

    npt.assert_almost_equal(abs(pts), np.array([0, 1, 0]), decimal=2)


# --- branch coverage: abrm_hp and abrm_ptx ---------------------------------


def test_abrm_hp_zero_inputs():
    # With no RF, no gradient and no off-resonance, a=1 and b=0.
    Nt, Ns = 8, 5
    rf_pulse = np.zeros(Nt)
    gamgdt = np.zeros((Nt, 1))
    xx = np.arange(Ns)
    a, b = rf.sim.abrm_hp(rf_pulse, gamgdt, xx, dom0dt=0)
    npt.assert_allclose(a, np.ones(Ns), atol=1e-6)
    npt.assert_allclose(b, np.zeros(Ns), atol=1e-6)


def test_abrm_hp_unitarity():
    # |a|^2 + |b|^2 == 1 (lossless SLR rotation).
    Nt, Ns = 16, 7
    rf_pulse = np.linspace(0, 1, Nt)
    gamgdt = np.random.randn(Nt, 1) * 0.01
    xx = np.linspace(-1, 1, Ns)
    a, b = rf.sim.abrm_hp(rf_pulse, gamgdt, xx, dom0dt=0.3)
    assert a.shape == (Ns,) and b.shape == (Ns,)
    npt.assert_allclose(np.abs(a) ** 2 + np.abs(b) ** 2, 1, atol=1e-6)


def test_abrm_ptx_sens_none():
    # Nt must equal Ndim here (abrm_ptx computes x @ g.T with x=[Ns,Ndim]).
    Nc, dim, Nt = 2, 2, 2
    Ns = dim * dim
    b1 = np.random.randn(Nc, Nt) + 1j * np.random.randn(Nc, Nt)
    x = np.stack(np.meshgrid(np.arange(dim), np.arange(dim)), -1).reshape(-1, 2)
    x = x.astype(np.float64)
    g = np.random.randn(2, Nt) * 1e-3
    a, b, m, mz = rf.sim.abrm_ptx(b1, x, g, dt=1e-6, sens=None)
    assert a.shape == b.shape == m.shape == mz.shape == (Ns, 1)
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(m))


def test_abrm_ptx_with_sens_and_fmap():
    Nc, dim, Nt = 2, 2, 2
    Ns = dim * dim
    b1 = np.random.randn(Nc, Nt) + 1j * np.random.randn(Nc, Nt)
    x = np.stack(np.meshgrid(np.arange(dim), np.arange(dim)), -1).reshape(-1, 2)
    x = x.astype(np.float64)
    g = np.random.randn(2, Nt) * 1e-3
    sens = np.ones((Nc, dim, dim))
    # non-zero off-resonance map exercises the B0 branch
    fmap = np.arange(Ns).reshape(dim, dim).astype(np.float64) * 10.0
    a, b, m, mz = rf.sim.abrm_ptx(b1, x, g, dt=1e-6, fmap=fmap, sens=sens)
    assert a.shape == b.shape == m.shape == mz.shape == (Ns, 1)
    assert np.all(np.isfinite(m)) and np.all(np.isfinite(mz))

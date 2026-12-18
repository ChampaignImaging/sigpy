import math

import numpy as np
import numpy.testing as npt

import sigpy.mri.rf as rf


def test_min_gradient():
    t = np.linspace(0, 1, 1000)
    kx = np.sin(2.0 * math.pi * t)
    ky = np.cos(2.0 * math.pi * t)
    kz = t
    k = np.stack((kx, ky, kz), axis=-1)

    (g, k, s, t) = rf.min_time_gradient(
        k, 0.0, 0.0, gmax=4, smax=15, dt=4e-3, gamma=4.257
    )

    npt.assert_almost_equal(np.max(t), 0.916, decimal=4)


def test_trap_grad():
    dt = 4e-6  # s
    area = 200 * dt
    dgdt = 18000  # g/cm/s
    gmax = 2  # g/cm

    trap, _ = rf.trap_grad(area, gmax, dgdt, dt)

    npt.assert_almost_equal(area, np.sum(trap) * dt, decimal=3)
    npt.assert_almost_equal(gmax, np.max(trap), decimal=1)


def test_min_trap_grad():
    dt = 4e-6  # s
    area = 200 * dt
    dgdt = 18000  # g/cm/s
    gmax = 2  # g/cm

    trap, _ = rf.min_trap_grad(area, gmax, dgdt, dt)

    npt.assert_almost_equal(area, np.sum(trap) * dt, decimal=3)
    npt.assert_almost_equal(gmax, np.max(trap), decimal=1)


# --- branch / function coverage for the rest of trajgrad --------------------


def test_min_trap_grad_zero_area():
    # area == 0 returns a zero waveform and 0 ramp points.
    trap, ramppts = rf.min_trap_grad(0, 2.0, 18000.0, 4e-6)
    assert ramppts == 0
    assert np.all(trap == 0)


def test_trap_grad_zero_area():
    trap, ramppts = rf.trap_grad(0, 2.0, 18000.0, 4e-6)
    assert ramppts == 0
    assert np.all(trap == 0)


def test_spiral_varden():
    g, k, t, s, dens = rf.spiral_varden(
        20.0,  # fov (cm)
        0.5,  # res (cm)
        4e-6,  # gts (s)
        20000.0,  # gslew (g/cm/s)
        2.0,  # gamp (g/cm)
        100.0,  # densamp
        80.0,  # dentrans
        2,  # nl
    )
    assert g.shape == k.shape and g.ndim == 2
    assert np.all(np.isfinite(g)) and np.all(np.isfinite(k))
    assert len(t) == g.shape[0] + 1


def test_epi():
    g, k, t, s = rf.epi(20.0, 64, 4, 4e-6, 2.0, 2000.0)
    assert g.shape == k.shape and g.ndim == 2
    assert np.all(np.isfinite(g)) and np.all(np.isfinite(k))


def test_rosette_constraint_exceeded(capsys):
    # gamp / gslew constraints exceeded -> prints and returns None before the
    # trajectory construction.
    out = rf.rosette(20.0, 100.0, 10.0, 4e-4, 5e-2, gamp=0.01, gslew=1e-6)
    assert out is None
    captured = capsys.readouterr().out
    assert "gmax exceeded" in captured or "smax exceeded" in captured


def test_spokes_grad():
    k = np.array([[0.0, 0.0], [1.0, 0.5], [-0.5, 1.0]])
    g = rf.spokes_grad(k, tbw=4, sl_thick=5.0, gmax=2.0, dgdtmax=18000.0, gts=4e-6)
    assert g.shape[0] == 3  # gx, gy, gz
    assert np.all(np.isfinite(g))


def test_traj_complex_roundtrip():
    k = np.arange(6) * 1j + np.arange(6, 12)
    arr = rf.traj_complex_to_array(k)
    assert arr.shape == (6, 2)
    npt.assert_array_equal(arr[:, 0] + 1j * arr[:, 1], k)
    npt.assert_array_equal(rf.traj_array_to_complex(arr), k)


def test_min_time_gradient_none_args():
    # g0=None / gfin=None exercise the default-arg branches of min_time_gradient.
    t = np.linspace(0, 1, 50)
    k = np.stack((np.sin(2 * np.pi * t), np.cos(2 * np.pi * t), t), axis=-1)
    g, k2, s, tt = rf.min_time_gradient(
        k, g0=None, gfin=None, gmax=4, smax=15, dt=4e-3, gamma=4.257
    )
    assert np.all(np.isfinite(tt))

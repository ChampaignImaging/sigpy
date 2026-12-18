"""Tests for sigpy.mri.rf.io (Siemens / GE / Philips RF waveform export)."""
import struct

import numpy as np
import numpy.testing as npt
import pytest

from sigpy.mri.rf import io


# --- siemens_rf (text .pta writer) ------------------------------------------


def test_siemens_rf_writes_file(tmp_path):
    pulse = np.arange(8, dtype=np.float64)
    name = str(tmp_path / "testpulse")
    io.siemens_rf(pulse, rfbw=1000, rfdurms=5.12, pulsename=name, comment="hi")

    fname = name + ".pta"
    with open(fname) as f:
        lines = f.read().splitlines()

    # header lines (9) + one data line per pulse point
    assert len(lines) == 9 + pulse.size
    assert lines[0] == "PULSENAME: {}".format(name)
    assert lines[1] == "COMMENT: {}".format("hi")

    # REFGRAD = 1000*rfbw*(rfdurms/5.12) / (42.577e06 * 0.01)
    refgrad = 1000.0 * 1000 * (5.12 / 5.12) / (42.577e06 * (10.0 / 1000.0))
    assert lines[2] == "REFGRAD: {:6.5f}".format(refgrad)
    assert lines[3] == "MINSLICE: {:6.5f}".format(0.5)
    assert lines[4] == "MAXSLICE: {:6.5f}".format(320.0)


def test_siemens_rf_normalizes_magnitude(tmp_path):
    # Data lines are <mag>\t<phase>\t;(idx); magnitude is normalized to [0,1].
    pulse = np.array([1.0, 2.0, 4.0])
    name = str(tmp_path / "p")
    io.siemens_rf(pulse, rfbw=100, rfdurms=2.0, pulsename=name)

    with open(name + ".pta") as f:
        data_lines = [l for l in f.read().splitlines() if ";" in l]

    assert len(data_lines) == 3
    mags = [float(l.split("\t")[0]) for l in data_lines]
    # 1/4, 2/4, 4/4 = 1.0
    npt.assert_allclose(mags, [0.25, 0.5, 1.0], atol=1e-6)


def test_siemens_rf_default_comment(tmp_path):
    name = str(tmp_path / "p")
    io.siemens_rf(np.ones(4), rfbw=100, rfdurms=1.0, pulsename=name)
    with open(name + ".pta") as f:
        lines = f.read().splitlines()
    assert lines[1] == "COMMENT: "


def test_siemens_rf_too_many_points_raises(tmp_path):
    pulse = np.ones(4097)
    with pytest.raises(AssertionError):
        io.siemens_rf(
            pulse, rfbw=100, rfdurms=1.0, pulsename=str(tmp_path / "p")
        )


# --- signa (GE binary writer) ------------------------------------------------


def _read_int16_be(path):
    with open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=">i2")


def test_signa_real_roundtrip(tmp_path):
    wav = np.array([0.1, -0.5, 0.3, 1.0], dtype=np.float64)
    fname = str(tmp_path / "grad")
    io.signa(wav, fname)  # scale=-1

    wmax = int("7ffe", 16)
    scale = 1 / np.max(np.abs(wav))
    expected = 2 * np.round(wav * scale * wmax / 2)

    npt.assert_array_equal(_read_int16_be(fname), expected.astype("int16"))


def test_signa_real_explicit_scale(tmp_path):
    wav = np.array([0.1, 0.2, 0.3])
    fname = str(tmp_path / "g")
    io.signa(wav, fname, scale=1.0)  # scale up to full short range

    wmax = int("7ffe", 16)
    expected = 2 * np.round(wav * wmax / 2)
    npt.assert_array_equal(_read_int16_be(fname), expected.astype("int16"))


def test_signa_complex_writes_two_files(tmp_path):
    wav = np.array([1 + 2j, 3 - 4j], dtype=np.complex64)
    fname = str(tmp_path / "rf")
    io.signa(wav, fname)  # writes <fname>.r and <fname>.i

    real = _read_int16_be(fname + ".r")
    imag = _read_int16_be(fname + ".i")
    assert real.size == 2 and imag.size == 2

    scale = 1 / max(np.max(np.abs(np.real(wav))), np.max(np.abs(np.imag(wav))))
    wmax = int("7ffe", 16)
    er = 2 * np.round(np.real(wav) * scale * wmax / 2)
    ei = 2 * np.round(np.imag(wav) * scale * wmax / 2)
    npt.assert_array_equal(real, er.astype("int16"))
    npt.assert_array_equal(imag, ei.astype("int16"))


# --- ge_rf_params / philips_rf_params (print-only calculators) --------------


def test_ge_rf_params_prints(capsys):
    rf = np.array([0.0, 1.0, 1.0, 0.0])
    io.ge_rf_params(rf, dt=4e-6)
    out = capsys.readouterr().out

    assert "GE RF Pulse Parameters:" in out
    for token in [
        "abswidth =",
        "effwidth =",
        "area =",
        "dtycyc =",
        "maxpw =",
        "max_b1 =",
        "int_b1_sqr =",
        "max_rms_b1 =",
    ]:
        assert token in out

    # n = 4, rfn = [0,1,1,0]
    assert "abswidth =  0.5" in out
    assert "effwidth =  0.5" in out
    assert "max_b1 =  1.0" in out


def test_philips_rf_params_prints(capsys):
    rf = np.array([0.0, 1.0, 1.0, 0.0])
    io.philips_rf_params(rf)
    out = capsys.readouterr().out

    assert "Philips RF Pulse Parameters" in out
    for token in ["am_c_teff", "am_c_trms", "am_c_tabs", "am_c_sym"]:
        assert token in out

    # am_c_sym = argmax(|rfn|)/n = 1/4 = 0.25
    assert "am_c_sym =  0.25" in out

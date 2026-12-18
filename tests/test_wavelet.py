import numpy as np
import numpy.testing as npt
import pytest

from sigpy import wavelet


def test_fwt():
    n = 8
    input = np.zeros(n, dtype=np.float32)
    input[0] = 1
    npt.assert_allclose(
        wavelet.fwt(input, level=1, wave_name="haar"),
        [1 / 2**0.5, 0, 0, 0, 1 / 2**0.5, 0, 0, 0],
    )


@pytest.mark.parametrize("n", range(5, 11))
def test_fwt_iwt(n):
    input = np.zeros(n, dtype=np.float32)
    input[0] = 1
    _, coeff_slices = wavelet.get_wavelet_shape([n])
    npt.assert_allclose(
        wavelet.iwt(wavelet.fwt(input), [n], coeff_slices), input
    )

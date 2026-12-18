import numpy as np
import pytest

from sigpy import config, interp

XP_PARAMS = [pytest.param("cpu", id="cpu")]
if config.cupy_enabled:
    XP_PARAMS.append(pytest.param("gpu", marks=pytest.mark.gpu, id="gpu"))

DTYPES = [np.float32, np.complex64]
NDIMS = [1, 2, 3]


def _get_xp(mode):
    if mode == "cpu":
        return np
    return pytest.importorskip("cupy")


@pytest.mark.parametrize("xp_mode", XP_PARAMS)
@pytest.mark.parametrize("ndim", NDIMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_interpolate_spline(xp_mode, ndim, dtype):
    xp = _get_xp(xp_mode)
    batch = 2
    shape = [3] + [1] * (ndim - 1)
    coord = xp.array(
        [
            [0.1] + [0] * (ndim - 1),
            [1.1] + [0] * (ndim - 1),
            [2.1] + [0] * (ndim - 1),
        ]
    )

    input = xp.array([[0, 1.0, 0]] * batch, dtype=dtype)
    input = input.reshape([batch] + shape)
    output = interp.interpolate(input, coord)
    output_expected = xp.array([[0.1, 0.9, 0]] * batch)
    xp.testing.assert_allclose(output, output_expected, atol=1e-7)


@pytest.mark.parametrize("xp_mode", XP_PARAMS)
@pytest.mark.parametrize("ndim", NDIMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_gridding_spline(xp_mode, ndim, dtype):
    xp = _get_xp(xp_mode)
    batch = 2
    shape = [3] + [1] * (ndim - 1)
    coord = xp.array(
        [
            [0.1] + [0] * (ndim - 1),
            [1.1] + [0] * (ndim - 1),
            [2.1] + [0] * (ndim - 1),
        ]
    )

    input = xp.array([[0, 1.0, 0]] * batch, dtype=dtype)
    output = interp.gridding(input, coord, [batch] + shape)
    output_expected = xp.array([[0, 0.9, 0.1]] * batch).reshape(
        [batch] + shape
    )
    xp.testing.assert_allclose(output, output_expected, atol=1e-7)


@pytest.mark.gpu
@pytest.mark.parametrize("ndim", NDIMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_interpolate_cpu_gpu(ndim, dtype):
    cp = pytest.importorskip("cupy")
    shape = [2, 20] + [1] * (ndim - 1)
    coord = np.random.random([10, ndim])

    input = np.random.random(shape).astype(dtype=dtype)
    output_cpu = interp.interpolate(input, coord, kernel="kaiser_bessel")
    output_gpu = interp.interpolate(
        cp.array(input), cp.array(coord), kernel="kaiser_bessel"
    ).get()
    np.testing.assert_allclose(output_cpu, output_gpu, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("ndim", NDIMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_gridding_cpu_gpu(ndim, dtype):
    cp = pytest.importorskip("cupy")
    shape = [2, 20] + [1] * (ndim - 1)
    coord = np.random.random([10, ndim])

    input = np.random.random([2, 10] + [1] * (ndim - 1)).astype(dtype=dtype)
    output_cpu = interp.gridding(input, coord, shape, kernel="kaiser_bessel")
    output_gpu = interp.gridding(
        cp.array(input), cp.array(coord), shape, kernel="kaiser_bessel"
    ).get()
    np.testing.assert_allclose(output_cpu, output_gpu, atol=1e-5)

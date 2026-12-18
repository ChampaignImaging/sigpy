import pickle

import numpy as np
import numpy.testing as npt
import pytest

from sigpy import backend, config, linop, util

DTYPES = [np.float32, np.float64, np.complex64, np.complex128]
DEVICE_PARAMS = [pytest.param(backend.cpu_device, id="cpu")]
if config.cupy_enabled:
    DEVICE_PARAMS.append(
        pytest.param(backend.Device(0), marks=pytest.mark.gpu, id="gpu")
    )


def _check_linop_unitary(A, device=backend.cpu_device, dtype=float):
    device = backend.Device(device)
    x = util.randn(A.ishape, dtype=dtype, device=device)
    xp = device.xp
    with device:
        xp.testing.assert_allclose(A.H * A * x, x, atol=1e-5, rtol=1e-5)


def _check_linop_linear(A, device=backend.cpu_device, dtype=float):
    device = backend.Device(device)
    a = util.randn([1], dtype=dtype, device=device)
    x = util.randn(A.ishape, dtype=dtype, device=device)
    y = util.randn(A.ishape, dtype=dtype, device=device)

    xp = device.xp
    with device:
        xp.testing.assert_allclose(
            A(a * x + y), a * A(x) + A(y), atol=1e-5, rtol=1e-5
        )


def _check_linop_adjoint(A, device=backend.cpu_device, dtype=float):
    device = backend.Device(device)
    x = util.randn(A.ishape, dtype=dtype, device=device)
    y = util.randn(A.oshape, dtype=dtype, device=device)

    xp = device.xp
    with device:
        lhs = xp.vdot(A * x, y)
        rhs = xp.vdot(A.H.H * x, y)
        xp.testing.assert_allclose(lhs, rhs, atol=1e-5, rtol=1e-5)

        rhs = xp.vdot(x, A.H * y)
        xp.testing.assert_allclose(lhs, rhs, rtol=1e-3)


def _check_linop_normal(A, device=backend.cpu_device, dtype=float):
    device = backend.Device(device)
    x = util.randn(A.ishape, dtype=dtype, device=device)

    xp = device.xp
    with device:
        lhs = A.H * A * x
        rhs = A.N * x
        xp.testing.assert_allclose(lhs, rhs, atol=1e-2, rtol=1e-3)


def _check_linop_pickleable(A):
    assert A.__repr__() == pickle.loads(pickle.dumps(A)).__repr__()


def test_Identity():
    shape = [5]
    A = linop.Identity(shape)
    x = util.randn(shape)

    npt.assert_allclose(A(x), x)
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_unitary(A)
    _check_linop_pickleable(A)


def test_Conj():
    shape = [5]
    Id = linop.Identity(shape)
    A = linop.Conj(Id)
    x = util.randn(shape)

    npt.assert_allclose(A(x), x)
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)


def test_Add():
    shape = [5]
    Id = linop.Identity(shape)
    A = linop.Add([Id, Id])
    x = util.randn(shape)

    npt.assert_allclose(A(x), 2 * x)
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)


def test_Compose():
    shape = [5]
    Id = linop.Identity(shape)
    A = linop.Compose([Id, Id])
    x = util.randn(shape)

    npt.assert_allclose(A(x), x)
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)


def test_Hstack():
    shape = [5]
    Id = linop.Identity(shape)
    x1 = util.randn(shape)
    x2 = util.randn(shape)
    x = util.vec([x1, x2])

    A = linop.Hstack([Id, Id])
    npt.assert_allclose(A(x), x1 + x2)
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)

    shape = [5, 3]
    Id = linop.Identity(shape)
    x1 = util.randn(shape)
    x2 = util.randn(shape)
    x = np.concatenate([x1, x2], axis=1)

    A = linop.Hstack([Id, Id], axis=1)
    npt.assert_allclose(A(x), x1 + x2)
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)


def test_Vstack():
    shape = [5]
    Id = linop.Identity(shape)
    x = util.randn(shape)

    A = linop.Vstack([Id, Id])
    npt.assert_allclose(A(x), util.vec([x, x]))
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)

    shape = [5, 3]
    Id = linop.Identity(shape)
    x = util.randn(shape)

    A = linop.Vstack([Id, Id], axis=1)
    npt.assert_allclose(A(x), np.concatenate([x, x], axis=1))
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)


def test_Diag():
    shape = [5]
    Id = linop.Identity(shape)
    x = util.randn([10])

    A = linop.Diag([Id, Id])
    npt.assert_allclose(A(x), x)
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)

    shape = [5, 3]
    Id = linop.Identity(shape)
    x = util.randn([5, 6])

    A = linop.Diag([Id, Id], iaxis=1, oaxis=1)
    npt.assert_allclose(A(x), x)
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_FFT(ndim, n):
    ishape = [n] * ndim
    A = linop.FFT(ishape)
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_unitary(A)
    _check_linop_pickleable(A)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_NUFFT(ndim, n):
    ishape = [3] * ndim
    coord = np.random.random([10, ndim])

    A = linop.NUFFT(ishape, coord, toeplitz=True, oversamp=2)
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)


def test_MatMul():
    mshape = (5, 4, 2)
    ishape = (5, 2, 3)
    A = linop.MatMul(ishape, util.randn(mshape))
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_linear(A)
    _check_linop_pickleable(A)


def test_RightMatMul():
    ishape = (5, 4, 2)
    mshape = (5, 2, 3)
    A = linop.RightMatMul(ishape, util.randn(mshape))
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_linear(A)
    _check_linop_pickleable(A)


def test_Multiply():
    # Test scalar
    ishape = [2]
    mult = 1.1

    A = linop.Multiply(ishape, mult)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_linear(A)
    _check_linop_pickleable(A)

    x = np.array([1.0, 2.0], dtype=np.complex128)
    y = np.array([1.1, 2.2], dtype=np.complex128)
    npt.assert_allclose(A * x, y)

    # Test simple
    ishape = [2]
    mult = np.array([1.0, 2.0])

    A = linop.Multiply(ishape, mult)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_linear(A)
    _check_linop_pickleable(A)

    x = np.array([1.0, 2.0], dtype=np.complex128)
    y = np.array([1.0, 4.0], dtype=np.complex128)
    npt.assert_allclose(A * x, y)

    # Test broadcasting
    ishape = [2]
    mult = np.array([[1.0, 2.0], [3.0, 4.0]])

    A = linop.Multiply(ishape, mult)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_linear(A)
    _check_linop_pickleable(A)

    x = np.array([1.0, 2.0], dtype=np.complex128)
    y = np.array([[1.0, 4.0], [3.0, 8.0]], dtype=np.complex128)
    npt.assert_allclose(A * x, y)


def test_Resize():
    ishape = [3]
    oshape = [5]

    A = linop.Resize(oshape, ishape)
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)

    A = linop.Resize(oshape, ishape, oshift=[1])
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)

    ishape = [5]
    oshape = [3]

    A = linop.Resize(oshape, ishape)
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)

    A = linop.Resize(oshape, ishape, ishift=[1])
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)


def test_Downsample():
    ishape = [5]
    factors = [2]

    A = linop.Downsample(ishape, factors)
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)

    A = linop.Downsample(ishape, factors, shift=[1])
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)


def test_Upsample():
    oshape = [5]
    factors = [2]

    A = linop.Downsample(oshape, factors)
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)

    A = linop.Downsample(oshape, factors, shift=[1])
    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)


def test_Interpolate():
    # Test linear interpolation.
    ishape = [5]
    coord = np.array([[0.5], [1.5], [2.5]])

    A = linop.Interpolate(ishape, coord)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_linear(A)
    _check_linop_pickleable(A)

    x = np.array([0.0, 1.0, 2.0, 1.0, 0.0])

    npt.assert_allclose([0.5, 1.5, 1.5], A * x)

    # Test no batch
    ishape = [2, 2]
    coord = np.array([[0, 0], [1, 0], [1.5, 0]]) / 4.0

    A = linop.Interpolate(ishape, coord)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_linear(A)
    _check_linop_pickleable(A)

    # Test batch
    ishape = [2, 2, 2]

    A = linop.Interpolate(ishape, coord)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_linear(A)
    _check_linop_pickleable(A)


def test_Wavelet():
    shape = [16]
    A = linop.Wavelet(shape, level=1, wave_name="haar")
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_unitary(A)
    _check_linop_pickleable(A)

    shape = [129]
    A = linop.Wavelet(shape)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_unitary(A)
    _check_linop_linear(A)
    _check_linop_pickleable(A)

    shape = [17]
    A = linop.Wavelet(shape, level=1)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_unitary(A)
    _check_linop_linear(A)
    _check_linop_pickleable(A)


def test_Circshift():
    shape = [8]
    shift = [4]
    A = linop.Circshift(shape, shift)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_linear(A)
    _check_linop_unitary(A)
    _check_linop_pickleable(A)


def test_FiniteDifference():
    shape = [8]
    A = linop.FiniteDifference(shape)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_linear(A)
    _check_linop_pickleable(A)


def test_Transpose():
    shape = [3, 4]
    A = linop.Transpose(shape)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_linear(A)
    _check_linop_unitary(A)
    _check_linop_pickleable(A)

    x = util.randn(shape)
    npt.assert_allclose(A(x), np.transpose(x))


def test_Sum():
    shape = [2, 3, 4, 2]
    axes = [1, 3]
    A = linop.Sum(shape, axes)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_linear(A)
    _check_linop_pickleable(A)


def test_ArrayToBlocks():
    ishape = [4]
    blk_shape = [2]
    blk_strides = [2]

    A = linop.ArrayToBlocks(ishape, blk_shape, blk_strides)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_linear(A)
    _check_linop_pickleable(A)

    x = np.array([1, 2, 3, 4], dtype=np.complex128)

    npt.assert_allclose(A(x), [[1, 2], [3, 4]])


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["full", "valid"])
def test_ConvolveData(device, dtype, mode):
    data_shape = [3, 4]
    filt = util.randn([2, 3], dtype=dtype)
    A = linop.ConvolveData(data_shape, filt, mode=mode)
    _check_linop_linear(A, dtype=dtype, device=device)
    _check_linop_adjoint(A, dtype=dtype, device=device)
    _check_linop_normal(A, dtype=dtype, device=device)
    _check_linop_pickleable(A)

    data_shape = [4, 3, 4]
    filt = util.randn([1, 4, 2, 3], dtype=dtype)
    A = linop.ConvolveData(data_shape, filt, mode=mode, multi_channel=True)
    _check_linop_linear(A, dtype=dtype, device=device)
    _check_linop_adjoint(A, dtype=dtype, device=device)
    _check_linop_normal(A, dtype=dtype, device=device)
    _check_linop_pickleable(A)

    data_shape = [1, 3, 4]
    filt = util.randn([4, 1, 2, 3], dtype=dtype)
    A = linop.ConvolveData(data_shape, filt, mode=mode, multi_channel=True)
    _check_linop_linear(A, dtype=dtype, device=device)
    _check_linop_adjoint(A, dtype=dtype, device=device)
    _check_linop_normal(A, dtype=dtype, device=device)
    _check_linop_pickleable(A)

    data_shape = [2, 3, 4]
    filt = util.randn([4, 2, 2, 3], dtype=dtype)
    A = linop.ConvolveData(data_shape, filt, mode=mode, multi_channel=True)
    _check_linop_linear(A, dtype=dtype, device=device)
    _check_linop_adjoint(A, dtype=dtype, device=device)
    _check_linop_normal(A, dtype=dtype, device=device)
    _check_linop_pickleable(A)

    data_shape = [2, 3, 4]
    filt = util.randn([4, 2, 2, 3], dtype=dtype)
    strides = [2, 2]
    A = linop.ConvolveData(
        data_shape,
        filt,
        mode=mode,
        strides=strides,
        multi_channel=True,
    )
    _check_linop_linear(A, dtype=dtype, device=device)
    _check_linop_adjoint(A, dtype=dtype, device=device)
    _check_linop_normal(A, dtype=dtype, device=device)
    _check_linop_pickleable(A)


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["full", "valid"])
def test_ConvolveFilter(device, dtype, mode):
    filt_shape = [2, 3]
    data = util.randn([3, 4], dtype=dtype)
    A = linop.ConvolveFilter(filt_shape, data, mode=mode)
    _check_linop_linear(A, dtype=dtype, device=device)
    _check_linop_adjoint(A, dtype=dtype, device=device)
    _check_linop_normal(A, dtype=dtype, device=device)
    _check_linop_pickleable(A)

    filt_shape = [1, 4, 2, 3]
    data = util.randn([4, 3, 4], dtype=dtype)
    A = linop.ConvolveFilter(
        filt_shape, data, mode=mode, multi_channel=True
    )
    _check_linop_linear(A, dtype=dtype, device=device)
    _check_linop_adjoint(A, dtype=dtype, device=device)
    _check_linop_normal(A, dtype=dtype, device=device)
    _check_linop_pickleable(A)

    filt_shape = [4, 1, 2, 3]
    data = util.randn([1, 3, 4], dtype=dtype)
    A = linop.ConvolveFilter(
        filt_shape, data, mode=mode, multi_channel=True
    )
    _check_linop_linear(A, dtype=dtype, device=device)
    _check_linop_adjoint(A, dtype=dtype, device=device)
    _check_linop_normal(A, dtype=dtype, device=device)
    _check_linop_pickleable(A)

    filt_shape = [4, 2, 2, 3]
    data = util.randn([2, 3, 4], dtype=dtype)
    A = linop.ConvolveFilter(
        filt_shape, data, mode=mode, multi_channel=True
    )
    _check_linop_linear(A, dtype=dtype, device=device)
    _check_linop_adjoint(A, dtype=dtype, device=device)
    _check_linop_normal(A, dtype=dtype, device=device)
    _check_linop_pickleable(A)

    filt_shape = [4, 2, 2, 3]
    strides = [2, 2]
    data = util.randn([2, 3, 4], dtype=dtype)
    A = linop.ConvolveFilter(
        filt_shape,
        data,
        mode=mode,
        strides=strides,
        multi_channel=True,
    )
    _check_linop_linear(A, dtype=dtype, device=device)
    _check_linop_adjoint(A, dtype=dtype, device=device)
    _check_linop_normal(A, dtype=dtype, device=device)
    _check_linop_pickleable(A)


def test_Slice():
    ishape = (5,)
    idx = slice(1, 3)
    A = linop.Slice(ishape, idx)
    x = np.arange(5)
    npt.assert_allclose(A(x), [1, 2])

    ishape = (5, 5)
    idx = (slice(1, 3), slice(1, 3))
    A = linop.Slice(ishape, idx)
    x = np.outer(np.arange(5), np.arange(5))
    npt.assert_allclose(A(x), [[1, 2], [2, 4]])

    _check_linop_linear(A)
    _check_linop_adjoint(A)
    _check_linop_normal(A)
    _check_linop_pickleable(A)

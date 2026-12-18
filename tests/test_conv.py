import numpy as np
import numpy.testing as npt
import pytest

from sigpy import backend, config, conv, util

DTYPES = [np.float32, np.float64, np.complex64, np.complex128]

DEVICE_PARAMS = [pytest.param(backend.cpu_device, id="cpu")]
if config.cupy_enabled:
    DEVICE_PARAMS.append(
        pytest.param(backend.Device(0), marks=pytest.mark.gpu, id="gpu")
    )


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("D", [1, 2, 3])
@pytest.mark.parametrize("dtype", DTYPES)
def test_convolve_valid(device, D, dtype):
    mode = "valid"
    xp = device.xp
    with device:
        data = util.dirac(
            [3] + [1] * (D - 1), device=device, dtype=dtype
        )
        filt = xp.ones([3] + [1] * (D - 1), dtype=dtype)
        output = backend.to_device(conv.convolve(data, filt, mode=mode))
        npt.assert_allclose(output, np.ones([1] * D), atol=1e-5)

        data = util.dirac(
            [3] + [1] * (D - 1), device=device, dtype=dtype
        )
        filt = xp.ones([2] + [1] * (D - 1), dtype=dtype)
        output = backend.to_device(conv.convolve(data, filt, mode=mode))
        npt.assert_allclose(
            output, np.ones([2] + [1] * (D - 1)), atol=1e-5
        )

        data = util.dirac([1, 3] + [1] * (D - 1), device=device, dtype=dtype)
        filt = xp.ones([2, 1, 3] + [1] * (D - 1), dtype=dtype)
        output = backend.to_device(
            conv.convolve(data, filt, mode=mode, multi_channel=True),
            backend.cpu_device,
        )
        npt.assert_allclose(
            output, np.ones([2, 1] + [1] * (D - 1)), atol=1e-5
        )

        data = util.dirac([1, 3] + [1] * (D - 1), device=device, dtype=dtype)
        filt = xp.ones([2, 1, 3] + [1] * (D - 1), dtype=dtype)
        strides = [2] + [1] * (D - 1)
        output = backend.to_device(
            conv.convolve(
                data,
                filt,
                mode=mode,
                strides=strides,
                multi_channel=True,
            ),
            backend.cpu_device,
        )
        npt.assert_allclose(
            output, np.ones([2, 1] + [1] * (D - 1)), atol=1e-5
        )


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("D", [1, 2, 3])
@pytest.mark.parametrize("dtype", DTYPES)
def test_convolve_full(device, D, dtype):
    mode = "full"
    xp = device.xp
    with device:
        data = util.dirac(
            [3] + [1] * (D - 1), device=device, dtype=dtype
        )
        filt = xp.ones([3] + [1] * (D - 1), dtype=dtype)
        output = backend.to_device(conv.convolve(data, filt, mode=mode))
        npt.assert_allclose(
            output,
            np.array([0, 1, 1, 1, 0]).reshape([5] + [1] * (D - 1)),
            atol=1e-5,
        )

        data = util.dirac(
            [3] + [1] * (D - 1), device=device, dtype=dtype
        )
        filt = xp.ones([2] + [1] * (D - 1), dtype=dtype)
        output = backend.to_device(conv.convolve(data, filt, mode=mode))
        npt.assert_allclose(
            output,
            np.array([0, 1, 1, 0]).reshape([4] + [1] * (D - 1)),
            atol=1e-5,
        )

        data = util.dirac([1, 3] + [1] * (D - 1), device=device, dtype=dtype)
        filt = xp.ones([2, 1, 3] + [1] * (D - 1), dtype=dtype)
        output = backend.to_device(
            conv.convolve(data, filt, mode=mode, multi_channel=True),
            backend.cpu_device,
        )
        npt.assert_allclose(
            output,
            np.array([[0, 1, 1, 1, 0], [0, 1, 1, 1, 0]]).reshape(
                [2, 5] + [1] * (D - 1)
            ),
            atol=1e-5,
        )

        data = util.dirac([1, 3] + [1] * (D - 1), device=device, dtype=dtype)
        filt = xp.ones([2, 1, 3] + [1] * (D - 1), dtype=dtype)
        strides = [2] + [1] * (D - 1)
        output = backend.to_device(
            conv.convolve(
                data,
                filt,
                mode=mode,
                strides=strides,
                multi_channel=True,
            )
        )
        npt.assert_allclose(
            output,
            np.array([[0, 1, 0], [0, 1, 0]]).reshape(
                [2, 3] + [1] * (D - 1)
            ),
            atol=1e-5,
        )


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_convolve_data_adjoint_valid(device, dtype):
    mode = "valid"
    xp = device.xp
    with device:
        output = xp.ones([1, 1], dtype=dtype)
        filt = xp.ones([1, 3], dtype=dtype)
        data_shape = [1, 3]
        data = backend.to_device(
            conv.convolve_data_adjoint(output, filt, data_shape, mode=mode)
        )
        npt.assert_allclose(data, [[1, 1, 1]], atol=1e-5)

        output = xp.ones([1, 2], dtype=dtype)
        filt = xp.ones([1, 2], dtype=dtype)
        data_shape = [1, 3]
        data = backend.to_device(
            conv.convolve_data_adjoint(output, filt, data_shape, mode=mode)
        )
        npt.assert_allclose(data, [[1, 2, 1]], atol=1e-5)

        output = xp.ones([2, 1, 1], dtype=dtype)
        filt = xp.ones([2, 1, 1, 3], dtype=dtype)
        data_shape = [1, 1, 3]
        data = backend.to_device(
            conv.convolve_data_adjoint(
                output,
                filt,
                data_shape,
                mode=mode,
                multi_channel=True,
            ),
            backend.cpu_device,
        )
        npt.assert_allclose(data, [[[2, 2, 2]]], atol=1e-5)

        output = xp.ones([2, 1, 1], dtype=dtype)
        filt = xp.ones([2, 1, 1, 3], dtype=dtype)
        data_shape = [1, 1, 4]
        strides = [1, 2]
        data = backend.to_device(
            conv.convolve_data_adjoint(
                output,
                filt,
                data_shape,
                mode=mode,
                strides=strides,
                multi_channel=True,
            ),
            backend.cpu_device,
        )
        npt.assert_allclose(data, [[[2, 2, 2, 0]]], atol=1e-5)


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_convolve_data_adjoint_full(device, dtype):
    mode = "full"
    xp = device.xp
    with device:
        output = xp.ones([1, 5], dtype=dtype)
        filt = xp.ones([1, 3], dtype=dtype)
        data_shape = [1, 3]
        data = backend.to_device(
            conv.convolve_data_adjoint(output, filt, data_shape, mode=mode)
        )
        npt.assert_allclose(data, [[3, 3, 3]], atol=1e-5)

        output = xp.ones([1, 4], dtype=dtype)
        filt = xp.ones([1, 2], dtype=dtype)
        data_shape = [1, 3]
        data = backend.to_device(
            conv.convolve_data_adjoint(output, filt, data_shape, mode=mode)
        )
        npt.assert_allclose(data, [[2, 2, 2]], atol=1e-5)

        output = xp.ones([2, 1, 5], dtype=dtype)
        filt = xp.ones([2, 1, 1, 3], dtype=dtype)
        data_shape = [1, 1, 3]
        data = backend.to_device(
            conv.convolve_data_adjoint(
                output,
                filt,
                data_shape,
                mode=mode,
                multi_channel=True,
            ),
            backend.cpu_device,
        )
        npt.assert_allclose(data, [[[6, 6, 6]]], atol=1e-5)

        output = xp.ones([2, 1, 5], dtype=dtype)
        filt = xp.ones([2, 1, 1, 3], dtype=dtype)
        data_shape = [1, 1, 8]
        strides = [1, 2]
        data = backend.to_device(
            conv.convolve_data_adjoint(
                output,
                filt,
                data_shape,
                mode=mode,
                strides=strides,
                multi_channel=True,
            ),
            backend.cpu_device,
        )
        npt.assert_allclose(data, [[[4, 2, 4, 2, 4, 2, 4, 2]]], atol=1e-5)


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_convolve_filter_adjoint_valid(device, dtype):
    mode = "valid"
    xp = device.xp
    with device:
        data = xp.ones([1, 3], dtype=dtype)
        output = xp.ones([1, 1], dtype=dtype)
        filt_shape = [1, 3]
        filt = backend.to_device(
            conv.convolve_filter_adjoint(
                output, data, filt_shape, mode=mode
            )
        )
        npt.assert_allclose(filt, [[1, 1, 1]], atol=1e-5)

        data = xp.ones([1, 3], dtype=dtype)
        output = xp.ones([1, 2], dtype=dtype)
        filt_shape = [1, 2]
        filt = backend.to_device(
            conv.convolve_filter_adjoint(
                output, data, filt_shape, mode=mode
            )
        )
        npt.assert_allclose(filt, [[2, 2]], atol=1e-5)

        data = xp.ones([1, 1, 3], dtype=dtype)
        output = xp.ones([2, 1, 1], dtype=dtype)
        filt_shape = [2, 1, 1, 3]
        filt = backend.to_device(
            conv.convolve_filter_adjoint(
                output,
                data,
                filt_shape,
                mode=mode,
                multi_channel=True,
            ),
            backend.cpu_device,
        )
        npt.assert_allclose(
            filt, [[[[1, 1, 1]]], [[[1, 1, 1]]]], atol=1e-5
        )

        data = xp.ones([1, 1, 4], dtype=dtype)
        output = xp.ones([2, 1, 1], dtype=dtype)
        filt_shape = [2, 1, 1, 3]
        strides = [1, 2]
        filt = backend.to_device(
            conv.convolve_filter_adjoint(
                output,
                data,
                filt_shape,
                mode=mode,
                strides=strides,
                multi_channel=True,
            ),
            backend.cpu_device,
        )
        npt.assert_allclose(
            filt, [[[[1, 1, 1]]], [[[1, 1, 1]]]], atol=1e-5
        )


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_convolve_filter_adjoint_full(device, dtype):
    mode = "full"
    xp = device.xp
    with device:
        data = xp.ones([1, 3], dtype=dtype)
        output = xp.ones([1, 5], dtype=dtype)
        filt_shape = [1, 3]
        filt = backend.to_device(
            conv.convolve_filter_adjoint(
                output, data, filt_shape, mode=mode
            )
        )
        npt.assert_allclose(filt, [[3, 3, 3]], atol=1e-5)

        data = xp.ones([1, 3], dtype=dtype)
        output = xp.ones([1, 4], dtype=dtype)
        filt_shape = [1, 2]
        filt = backend.to_device(
            conv.convolve_filter_adjoint(
                output, data, filt_shape, mode=mode
            )
        )
        npt.assert_allclose(filt, [[3, 3]], atol=1e-5)

        data = xp.ones([1, 1, 3], dtype=dtype)
        output = xp.ones([2, 1, 5], dtype=dtype)
        filt_shape = [2, 1, 1, 3]
        filt = backend.to_device(
            conv.convolve_filter_adjoint(
                output,
                data,
                filt_shape,
                mode=mode,
                multi_channel=True,
            ),
            backend.cpu_device,
        )
        npt.assert_allclose(
            filt, [[[[3, 3, 3]]], [[[3, 3, 3]]]], atol=1e-5
        )

        data = xp.ones([1, 1, 3], dtype=dtype)
        output = xp.ones([2, 1, 3], dtype=dtype)
        filt_shape = [2, 1, 1, 3]
        strides = [1, 2]
        filt = backend.to_device(
            conv.convolve_filter_adjoint(
                output,
                data,
                filt_shape,
                mode=mode,
                strides=strides,
                multi_channel=True,
            ),
            backend.cpu_device,
        )
        npt.assert_allclose(
            filt, [[[[2, 1, 2]]], [[[2, 1, 2]]]], atol=1e-5
        )

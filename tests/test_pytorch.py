import numpy as np
import numpy.testing as npt
import pytest

from sigpy import backend, config, linop, pytorch

# The whole module requires pytorch; skip cleanly on machines without it.
torch = pytest.importorskip("torch")

DEVICE_PARAMS = [pytest.param(backend.cpu_device, id="cpu")]
if config.cupy_enabled:
    DEVICE_PARAMS.append(
        pytest.param(backend.Device(0), marks=pytest.mark.gpu, id="gpu")
    )


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_to_pytorch(device, dtype):
    xp = device.xp
    array = xp.array([1, 2, 3], dtype=dtype)
    tensor = pytorch.to_pytorch(array)
    array[0] = 0
    torch.testing.assert_allclose(
        tensor,
        torch.tensor(
            [0, 2, 3],
            dtype=tensor.dtype,
            device=tensor.device,
        ),
    )


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_to_pytorch_complex(device, dtype):
    xp = device.xp
    array = xp.array([1 + 1j, 2 + 2j, 3 + 3j], dtype=dtype)
    tensor = pytorch.to_pytorch(array)
    array[0] = 0
    torch.testing.assert_allclose(
        tensor,
        torch.tensor(
            [[0, 0], [2, 2], [3, 3]],
            dtype=tensor.dtype,
            device=tensor.device,
        ),
    )


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_from_pytorch(device, dtype):
    if device == backend.cpu_device:
        torch_device = torch.device("cpu")
    else:
        torch_device = torch.device("cuda:0")

    tensor = torch.tensor([1, 2, 3], dtype=dtype, device=torch_device)
    array = pytorch.from_pytorch(tensor)
    array[0] = 0
    np.testing.assert_allclose(tensor.cpu().numpy(), [0, 2, 3])


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_from_pytorch_complex(device, dtype):
    if device == backend.cpu_device:
        torch_device = torch.device("cpu")
    else:
        torch_device = torch.device("cuda:0")

    tensor = torch.tensor(
        [[1, 1], [2, 2], [3, 3]], dtype=dtype, device=torch_device
    )
    array = pytorch.from_pytorch(tensor, iscomplex=True)
    xp = device.xp
    xp.testing.assert_array_equal(array, [1 + 1j, 2 + 2j, 3 + 3j])
    array[0] -= 1
    np.testing.assert_allclose(tensor.cpu().numpy(), [[0, 1], [2, 2], [3, 3]])


def test_to_pytorch_function():
    A = linop.Resize([5], [3])
    x = np.array([1, 2, 3], dtype=np.float64)
    y = np.ones([5])

    f = pytorch.to_pytorch_function(A).apply
    x_torch = pytorch.to_pytorch(x)
    npt.assert_allclose(f(x_torch).detach().numpy(), A(x))

    y_torch = pytorch.to_pytorch(y)
    loss = (f(x_torch) - y_torch).pow(2).sum() / 2
    loss.backward()
    npt.assert_allclose(x_torch.grad.detach().numpy(), A.H(A(x) - y))


def test_to_pytorch_function_complex():
    A = linop.FFT([3])
    x = np.array([1 + 1j, 2 + 2j, 3 + 3j], dtype=np.complex128)
    y = np.ones([3], dtype=np.complex128)

    f = pytorch.to_pytorch_function(
        A, input_iscomplex=True, output_iscomplex=True
    ).apply
    x_torch = pytorch.to_pytorch(x)
    npt.assert_allclose(
        f(x_torch).detach().numpy().ravel(), A(x).view(np.float64)
    )

    y_torch = pytorch.to_pytorch(y)
    loss = (f(x_torch) - y_torch).pow(2).sum() / 2
    loss.backward()
    npt.assert_allclose(
        x_torch.grad.detach().numpy().ravel(), A.H(A(x) - y).view(np.float64)
    )

"""Tests for sigpy.backend: the Device abstraction, array helpers, and a
genuine multi-GPU NCCL collective test.

``sp.Communicator`` performs NCCL all-reduce across CUDA devices when
``config.nccl_enabled`` and ``MPI`` has more than one rank (``comm.size > 1``).
That path is only truly exercised with multiple GPUs *and* multiple MPI ranks,
so the multi-GPU test here is marked ``gpu`` + ``mpi`` and is intended to run
under ``mpiexec -n N`` with as many ranks as qualified GPUs.

A GPU is "qualified" when its VRAM is above ``min_vram_gb`` GiB and its compute
capability is at least ``(min_cc_major, min_cc_minor)``; these are configurable
pytest ini options in ``[tool.pytest.ini_options]`` (see ``conftest.py``).
"""
import numpy as np
import numpy.testing as npt
import pytest

import sigpy as sp
from sigpy import backend, config

CPU = backend.cpu_device

# GPU device ids available on this host (empty on CPU-only boxes). Core helper
# tests are parametrized over these; each case is gpu-marked so it is skipped
# when cupy/GPUs are absent.
GPU_DEVICES = []
if config.cupy_enabled:
    import cupy as cp

    GPU_DEVICES = [
        pytest.param(
            backend.Device(i), marks=pytest.mark.gpu, id="gpu{}".format(i)
        )
        for i in range(cp.cuda.runtime.getDeviceCount())
    ]


def _qualified_gpu_ids(pytestconfig):
    """Return device ids of GPUs meeting the configured VRAM / CC thresholds."""
    import cupy as cp

    min_vram = float(pytestconfig.getini("min_vram_gb")) * (1024 ** 3)
    min_cc = (
        int(pytestconfig.getini("min_cc_major")),
        int(pytestconfig.getini("min_cc_minor")),
    )

    runtime = cp.cuda.runtime
    return [
        i
        for i in range(runtime.getDeviceCount())
        if runtime.getDeviceProperties(i)["totalGlobalMem"] > min_vram
        and (
            runtime.getDeviceProperties(i)["major"],
            runtime.getDeviceProperties(i)["minor"],
        )
        >= min_cc
    ]


@pytest.mark.gpu
@pytest.mark.mpi
def test_communicator_nccl_allreduce_multigpu(pytestconfig):
    """All-reduce across up to all qualifying GPUs using the NCCL path.

    Each MPI rank is mapped to a distinct qualifying GPU; the data is
    distributed per rank and every rank must converge on the global sum.
    Requires free multi-rank MPI (mpiexec -n > 1) and >= 1 qualifying GPU.
    """
    if not config.mpi4py_enabled:
        pytest.skip("mpi4py not available")

    comm = sp.Communicator()
    if comm.size < 2:
        pytest.skip("multi-GPU NCCL requires mpiexec -n > 1")

    qualified = _qualified_gpu_ids(pytestconfig)
    if not qualified:
        pytest.skip("no GPU meets min VRAM / compute-capability thresholds")
    if comm.rank >= len(qualified):
        pytest.skip(
            "only {} qualified GPU(s) available for {} rank(s)".format(
                len(qualified), comm.size
            )
        )

    dev = backend.Device(qualified[comm.rank])
    assert dev.id >= 0  # must be an actual GPU, not CPU

    n = 64
    # Each rank seeds a tensor with a distinct value (rank+1). After the
    # collective, every rank must hold the sum over all ranks.
    expected = float(comm.size * (comm.size + 1) / 2)

    xp = dev.xp
    with dev:
        x = xp.full(n, comm.rank + 1, dtype=np.float32)
        comm.allreduce(x)  # in-place; NCCL path (CUDA tensor + multi-rank)
        npt.assert_equal(backend.to_device(x, -1), expected)


# --- Device -----------------------------------------------------------------


def test_cpu_device_id():
    assert CPU.id == -1
    assert int(CPU) == -1
    assert repr(CPU) == "<CPU Device>"


def test_device_protocols_cpu():
    d = backend.Device(-1)
    assert d == CPU
    assert d == -1
    assert d != 0
    assert d.xp is np


@pytest.mark.parametrize("dev", GPU_DEVICES)
def test_device_protocols_gpu(dev):
    assert dev.id >= 0
    assert int(dev) == dev.id
    assert dev == backend.Device(dev.id)
    assert dev != -1
    assert dev != CPU
    import cupy as cp

    assert dev.xp is cp


@pytest.mark.parametrize("dev", GPU_DEVICES)
def test_device_context_manager(dev):
    # Entering the device context must make it the current cupy device.
    import cupy as cp

    prev = cp.cuda.runtime.getDevice()
    try:
        with dev:
            assert cp.cuda.runtime.getDevice() == dev.id
            arr = dev.xp.zeros(4)  # allocated on this device
            assert arr.device.id == dev.id
    finally:
        cp.cuda.runtime.setDevice(prev)


# --- get_array_module / get_device ------------------------------------------


def test_get_array_module_numpy():
    assert backend.get_array_module(np.zeros(3)) is np


@pytest.mark.parametrize("dev", GPU_DEVICES)
def test_get_array_module_cupy(dev):
    with dev:
        arr = dev.xp.zeros(3)
    assert backend.get_array_module(arr) is dev.xp


def test_get_device_numpy():
    assert backend.get_device(np.zeros(3)) is CPU


@pytest.mark.parametrize("dev", GPU_DEVICES)
def test_get_device_cupy(dev):
    with dev:
        arr = dev.xp.zeros(3)
    got = backend.get_device(arr)
    assert got == dev
    assert got.id == dev.id


# --- to_device ---------------------------------------------------------------


def test_to_device_cpu_is_same_object():
    arr = np.zeros(3)
    assert backend.to_device(arr, CPU) is arr
    assert backend.to_device(arr, -1) is arr


@pytest.mark.parametrize("dev", GPU_DEVICES)
def test_to_device_cpu_to_gpu_to_cpu(dev):
    arr = np.arange(4, dtype=np.float32)
    g = backend.to_device(arr, dev)
    assert backend.get_device(g) == dev
    npt.assert_array_equal(backend.to_device(g, CPU), arr)


# --- copyto ------------------------------------------------------------------


def test_copyto_cpu_to_cpu():
    out = np.zeros(3)
    inp = np.arange(3)
    backend.copyto(out, inp)
    npt.assert_array_equal(out, inp)


@pytest.mark.parametrize("dev", GPU_DEVICES)
def test_copyto_cpu_to_gpu_to_cpu(dev):
    import cupy as cp

    inp = np.arange(3, dtype=np.float32)
    gpu_out = cp.zeros(3, dtype=np.float32)
    backend.copyto(gpu_out, inp)  # cpu -> gpu
    npt.assert_array_equal(cp.asnumpy(gpu_out), inp)

    cpu_out = np.zeros(3)
    backend.copyto(cpu_out, gpu_out)  # gpu -> cpu
    npt.assert_array_equal(cpu_out, inp)


@pytest.mark.parametrize("dev", GPU_DEVICES)
def test_copyto_gpu_to_gpu(dev):
    with dev:
        out = dev.xp.zeros(3, dtype=np.float32)
        inp = dev.xp.arange(3, dtype=np.float32)
    backend.copyto(out, inp)
    npt.assert_array_equal(backend.to_device(out, CPU), np.arange(3))


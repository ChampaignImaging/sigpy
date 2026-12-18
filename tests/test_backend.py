"""Tests for sigpy.backend, including a genuine multi-GPU NCCL collective test.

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

"""Shared pytest fixtures and marker-based skips for the SigPy test suite.

SigPy's optional backends (cupy, pytorch, mpi4py) are probed at import time in
``sigpy.config``. Tests for these should be marked ``@pytest.mark.gpu`` /
``@pytest.mark.pytorch`` / ``@pytest.mark.mpi`` instead of hiding
``if config.*_enabled:`` branches inside individual tests. This conftest turns
those markers into real skips, so the same suite runs green on hosts missing any
optional backend and exercises those paths where the backend is installed.
"""
import pytest

from sigpy import config


def pytest_addoption(parser):
    """Register configurable thresholds for the multi-GPU (NCCL) test."""
    parser.addini(
        "min_vram_gb",
        "Minimum GPU VRAM (GiB, exclusive) for multi-GPU tests to use a GPU",
        default="8",
    )
    parser.addini(
        "min_cc_major",
        "Minimum GPU compute capability (major) for multi-GPU tests",
        default="3",
    )
    parser.addini(
        "min_cc_minor",
        "Minimum GPU compute capability (minor) for multi-GPU tests",
        default="0",
    )


def pytest_collection_modifyitems(items):
    """Skip gpu/pytorch/mpi-marked tests when their optional backend is missing."""
    if not config.cupy_enabled:
        skip_gpu = pytest.mark.skip(reason="cupy not available")
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(skip_gpu)

    if not config.pytorch_enabled:
        skip_pt = pytest.mark.skip(reason="pytorch not available")
        for item in items:
            if "pytorch" in item.keywords:
                item.add_marker(skip_pt)

    if not config.mpi4py_enabled:
        skip_mpi = pytest.mark.skip(reason="mpi4py not available")
        for item in items:
            if "mpi" in item.keywords:
                item.add_marker(skip_mpi)

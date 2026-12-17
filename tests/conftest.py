"""Shared pytest fixtures and marker-based skips for the SigPy test suite.

SigPy's optional backends (cupy, pytorch, mpi4py) are probed at import time in
``sigpy.config``. Tests for these should be marked ``@pytest.mark.gpu`` /
``@pytest.mark.pytorch`` instead of hiding ``if config.*_enabled:`` branches
inside individual tests. This conftest turns those markers into real skips,
so the same suite runs green on CPU-only hosts and exercises the GPU paths on
machines where cupy/pytorch are installed.
"""
import pytest

from sigpy import config


def pytest_collection_modifyitems(items):
    """Skip gpu/pytorch-marked tests when their optional backend is missing."""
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

import numpy as np
import numpy.testing as npt
import pytest

from sigpy import thresh


def test_l2_proj():
    x = np.ones(5)
    y = np.full(5, 1 / 5**0.5)
    npt.assert_allclose(thresh.l2_proj(1, x), y)

    x = np.ones(5)
    y = np.ones(5)
    npt.assert_allclose(thresh.l2_proj(5**0.5, x), y)

    x = np.ones(5)
    y = np.ones(5)
    npt.assert_allclose(thresh.l2_proj(10, x), y)


def test_linf_proj():
    x = np.ones(5)
    y = np.ones(5)
    npt.assert_allclose(thresh.linf_proj(1.1, x), y)

    x = np.ones(5)
    y = np.ones(5) * 0.1
    npt.assert_allclose(thresh.linf_proj(0.1, x), y)

    x = [-2, -1, 0, 1, 2]
    y = [-1, -1, 0, 1, 1]
    npt.assert_allclose(thresh.linf_proj(1, x), y)


def test_psd_proj():
    x = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -2]])
    y = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    npt.assert_allclose(thresh.psd_proj(x), y)


def test_soft_thresh():
    x = np.array([-2, -1.5, -1, 0.5, 0, 0.5, 1, 1.5, 2])
    y = np.array([-1, -0.5, 0, 0, 0, 0, 0, 0.5, 1])

    npt.assert_allclose(thresh.soft_thresh(1, x), y)


def test_hard_thresh():
    x = np.array([-2, -1.5, -1, 0.5, 0, 0.5, 1, 1.5, 2])
    y = np.array([-2, -1.5, 0, 0, 0, 0, 0, 1.5, 2])

    npt.assert_allclose(thresh.hard_thresh(1, x), y)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "func,expected",
    [
        (thresh.soft_thresh, [-1, -0.5, 0, 0, 0, 0, 0, 0.5, 1]),
        (thresh.hard_thresh, [-2, -1.5, 0, 0, 0, 0, 0, 1.5, 2]),
    ],
)
def test_soft_hard_thresh_cuda(func, expected):
    cp = pytest.importorskip("cupy")
    x = cp.array([-2, -1.5, -1, 0.5, 0, 0.5, 1, 1.5, 2])
    y = cp.array(expected)
    lamda = cp.array([1.0])

    cp.testing.assert_allclose(func(lamda, x), y)

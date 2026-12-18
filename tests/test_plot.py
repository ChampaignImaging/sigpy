"""Tests for sigpy.plot (matplotlib plotting helpers).

Forces the headless ``Agg`` backend so tests never open a window. Constructors
call ``plt.show()`` which is a no-op (with a warning) under Agg.
"""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpy.testing as npt
import pytest

from sigpy import plot


@pytest.fixture(autouse=True)
def _close_figs():
    """Close any matplotlib figures created by each test."""
    yield
    plt.close("all")


class _FakeEvent:
    def __init__(self, key):
        self.key = key


# --- pure helpers -----------------------------------------------------------


def test_mosaic_shape():
    for batch in range(1, 12):
        mshape = plot.mosaic_shape(batch)
        assert mshape[0] * mshape[1] >= batch
        assert mshape[0] <= mshape[1]
        assert mshape[0] >= 1


def test_array_to_image_2d():
    arr = np.ones((4, 5))
    npt.assert_array_equal(plot.array_to_image(arr), arr)


def test_array_to_image_mosaic():
    # batch of 2 frames [batch, y, x] -> flattened to a single mosaic image.
    arr = np.arange(24).reshape(2, 3, 4)
    img = plot.array_to_image(arr)
    assert img.shape == (3, 8)
    npt.assert_array_equal(img[:3, :4], arr[0])
    npt.assert_array_equal(img[:3, 4:], arr[1])


def test_array_to_image_color_needs_more_than_one():
    # 3D color input is returned as-is (no mosaic).
    arr = np.zeros((3, 4, 4))
    img = plot.array_to_image(arr, color=True)
    assert img.shape == (3, 4, 4)


def test_array_to_image_color_no_normalize_when_zero():
    # All-zero color array must skip normalization (would divide by zero).
    arr = np.zeros((2, 3, 3, 3))
    img = plot.array_to_image(arr, color=True)
    assert img.shape == (3, 6, 3)
    assert img.max() == 0


def test_array_to_image_color_normalizes():
    arr = np.zeros((2, 2, 2, 3))
    arr[..., 0] = 4.0  # make max == 4 so normalization divides
    img = plot.array_to_image(arr, color=True)
    assert img.shape == (2, 4, 3)
    npt.assert_allclose(img.max(), 1.0)


# --- ImagePlot --------------------------------------------------------------


def test_image_plot_2d_real():
    p = plot.ImagePlot(np.random.rand(8, 8), title="t")
    assert p.fig is not None
    assert p.axim is not None
    assert p.mode == "r"


def test_image_plot_2d_complex():
    im = np.random.rand(8, 8) + 1j * np.random.rand(8, 8)
    p = plot.ImagePlot(im)
    assert p.mode == "m"


def test_image_plot_2d_raises_for_1d():
    with pytest.raises(TypeError):
        plot.ImagePlot(np.zeros(3))


def test_image_plot_3d():
    p = plot.ImagePlot(np.random.rand(4, 8, 8))
    assert p.ndim == 3
    assert p.z is None


def test_image_plot_3d_rgb_color():
    # color axis has size 3; x/y/z explicitly on distinct axes to avoid the
    # pre-existing x/c collision quirk in plot.update_image.
    im = np.random.rand(3, 4, 4)
    p = plot.ImagePlot(im, x=-1, y=-2, z=None, c=0, colormap="jet")
    assert p.c == 0
    assert p.axim is not None


def test_image_plot_hide_axes():
    p = plot.ImagePlot(np.random.rand(8, 8), hide_axes=True)
    assert p.hide_axes is True


def test_image_plot_key_press_safe():
    im = np.random.rand(4, 8, 8) + 1j * np.random.rand(4, 8, 8)
    p = plot.ImagePlot(im)
    # hide axes toggle
    p.key_press(_FakeEvent("a"))
    assert p.hide_axes is True
    # mode switches (skip 'g'/'v' which pipe to ffmpeg)
    for key in ["m", "p", "r", "i", "l", "q"]:
        p.key_press(_FakeEvent(key))
        if key in ["m", "p", "r", "i", "l"]:
            assert p.mode == key


# --- LinePlot ---------------------------------------------------------------


def test_line_plot_1d():
    p = plot.LinePlot(np.random.rand(16))
    assert p.axarr is not None


@pytest.mark.parametrize("mode", ["m", "p", "r", "i", "l"])
def test_line_plot_2d_modes(mode):
    arr = np.random.rand(4, 16) + 1j * np.random.rand(4, 16)
    p = plot.LinePlot(arr, mode=mode)
    assert p.axarr is not None
    assert p.mode == mode


def test_line_plot_hide_axes():
    p = plot.LinePlot(np.random.rand(8), hide_axes=True)
    assert p.hide_axes is True


# --- ScatterPlot ------------------------------------------------------------


def test_scatter_plot_with_data():
    coord = np.random.rand(20, 2)
    data = np.random.rand(20)
    p = plot.ScatterPlot(coord, data)
    assert p.axsc is not None
    npt.assert_array_equal(p.data, data)


def test_scatter_plot_default_data():
    coord = np.random.rand(10, 2)
    p = plot.ScatterPlot(coord)
    npt.assert_array_equal(p.data, np.ones(10))


def test_scatter_plot_requires_2d_coord():
    with pytest.raises(AssertionError):
        plot.ScatterPlot(np.random.rand(10, 3))

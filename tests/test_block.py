import numpy as np
import pytest

from sigpy import block, config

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
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("ndim", NDIMS)
def test_array_to_blocks(xp_mode, dtype, ndim):
    xp = _get_xp(xp_mode)
    input = xp.array([0, 1, 2, 3, 4, 5], dtype=dtype).reshape(
        [6] + [1] * (ndim - 1)
    )

    blk_shape = [1] + [1] * (ndim - 1)
    blk_strides = [1] + [1] * (ndim - 1)
    output = xp.array([[0], [1], [2], [3], [4], [5]], dtype=dtype).reshape(
        [6] + [1] * (ndim - 1) + [1] + [1] * (ndim - 1)
    )
    xp.testing.assert_allclose(
        output, block.array_to_blocks(input, blk_shape, blk_strides)
    )

    blk_shape = [2] + [1] * (ndim - 1)
    blk_strides = [1] + [1] * (ndim - 1)
    output = xp.array(
        [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]], dtype=dtype
    ).reshape([5] + [1] * (ndim - 1) + [2] + [1] * (ndim - 1))
    xp.testing.assert_allclose(
        output, block.array_to_blocks(input, blk_shape, blk_strides)
    )

    blk_shape = [2] + [1] * (ndim - 1)
    blk_strides = [2] + [1] * (ndim - 1)
    output = xp.array([[0, 1], [2, 3], [4, 5]], dtype=dtype).reshape(
        [3] + [1] * (ndim - 1) + [2] + [1] * (ndim - 1)
    )
    xp.testing.assert_allclose(
        output, block.array_to_blocks(input, blk_shape, blk_strides)
    )

    blk_shape = [3] + [1] * (ndim - 1)
    blk_strides = [2] + [1] * (ndim - 1)
    output = xp.array([[0, 1, 2], [2, 3, 4]], dtype=dtype).reshape(
        [2] + [1] * (ndim - 1) + [3] + [1] * (ndim - 1)
    )
    xp.testing.assert_allclose(
        output, block.array_to_blocks(input, blk_shape, blk_strides)
    )


@pytest.mark.parametrize("xp_mode", XP_PARAMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("ndim", NDIMS)
def test_blocks_to_array(xp_mode, dtype, ndim):
    xp = _get_xp(xp_mode)
    shape = [6] + [1] * (ndim - 1)

    blk_shape = [1] + [1] * (ndim - 1)
    blk_strides = [1] + [1] * (ndim - 1)
    input = xp.array([[0], [1], [2], [3], [4], [5]], dtype=dtype).reshape(
        [6] + [1] * (ndim - 1) + [1] + [1] * (ndim - 1)
    )
    output = xp.array([0, 1, 2, 3, 4, 5], dtype=dtype).reshape(
        [6] + [1] * (ndim - 1)
    )
    xp.testing.assert_allclose(
        output,
        block.blocks_to_array(input, shape, blk_shape, blk_strides),
    )

    blk_shape = [2] + [1] * (ndim - 1)
    blk_strides = [1] + [1] * (ndim - 1)
    input = xp.array(
        [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]], dtype=dtype
    ).reshape([5] + [1] * (ndim - 1) + [2] + [1] * (ndim - 1))
    output = xp.array([0, 2, 4, 6, 8, 5], dtype=dtype).reshape(
        [6] + [1] * (ndim - 1)
    )
    xp.testing.assert_allclose(
        output,
        block.blocks_to_array(input, shape, blk_shape, blk_strides),
    )

    blk_shape = [2] + [1] * (ndim - 1)
    blk_strides = [2] + [1] * (ndim - 1)
    input = xp.array([[0, 1], [2, 3], [4, 5]], dtype=dtype).reshape(
        [3] + [1] * (ndim - 1) + [2] + [1] * (ndim - 1)
    )
    output = xp.array([0, 1, 2, 3, 4, 5], dtype=dtype).reshape(
        [6] + [1] * (ndim - 1)
    )
    xp.testing.assert_allclose(
        output,
        block.blocks_to_array(input, shape, blk_shape, blk_strides),
    )

    blk_shape = [3] + [1] * (ndim - 1)
    blk_strides = [2] + [1] * (ndim - 1)
    input = xp.array([[0, 1, 2], [2, 3, 4]], dtype=dtype).reshape(
        [2] + [1] * (ndim - 1) + [3] + [1] * (ndim - 1)
    )
    output = xp.array([0, 1, 4, 3, 4, 0], dtype=dtype).reshape(
        [6] + [1] * (ndim - 1)
    )
    xp.testing.assert_allclose(
        output,
        block.blocks_to_array(input, shape, blk_shape, blk_strides),
    )

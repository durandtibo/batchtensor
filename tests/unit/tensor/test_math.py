from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal

from batchtensor.tensor import (
    cumprod_along_batch,
    cumprod_along_seq,
    cumsum_along_batch,
    cumsum_along_seq,
)

if TYPE_CHECKING:
    from collections.abc import Callable

DTYPES = [torch.float, torch.double, torch.long]


#########################################
#     Tests for cumprod_along_batch     #
#########################################


@pytest.mark.parametrize("dtype", DTYPES)
def test_cumprod_along_batch(dtype: torch.dtype) -> None:
    assert objects_are_equal(
        cumprod_along_batch(torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]], dtype=dtype)),
        torch.tensor([[1, 2], [3, 8], [15, 48], [105, 384], [945, 3840]], dtype=dtype),
    )


#######################################
#     Tests for cumprod_along_seq     #
#######################################


@pytest.mark.parametrize("dtype", DTYPES)
def test_cumprod_along_seq(dtype: torch.dtype) -> None:
    assert objects_are_equal(
        cumprod_along_seq(torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=dtype)),
        torch.tensor([[1, 2, 6, 24, 120], [6, 42, 336, 3024, 30240]], dtype=dtype),
    )


########################################
#     Tests for cumsum_along_batch     #
########################################


@pytest.mark.parametrize("dtype", DTYPES)
def test_cumsum_along_batch(dtype: torch.dtype) -> None:
    assert objects_are_equal(
        cumsum_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]], dtype=dtype)),
        torch.tensor([[0, 1], [2, 4], [6, 9], [12, 16], [20, 25]], dtype=dtype),
    )


######################################
#     Tests for cumsum_along_seq     #
######################################


@pytest.mark.parametrize("dtype", DTYPES)
def test_cumsum_along_seq(dtype: torch.dtype) -> None:
    assert objects_are_equal(
        cumsum_along_seq(torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], dtype=dtype)),
        torch.tensor([[0, 1, 3, 6, 10], [5, 11, 18, 26, 35]], dtype=dtype),
    )


#####################################
#     Tests for the edge cases      #
#####################################

CUM_FUNCS = [cumprod_along_batch, cumprod_along_seq, cumsum_along_batch, cumsum_along_seq]


@pytest.mark.parametrize("func", CUM_FUNCS)
def test_cum_empty_batch_keeps_shape(func: Callable[[torch.Tensor], torch.Tensor]) -> None:
    assert objects_are_equal(func(torch.zeros(0, 3)), torch.zeros(0, 3))


@pytest.mark.parametrize("func", CUM_FUNCS)
def test_cum_single_item_is_unchanged(func: Callable[[torch.Tensor], torch.Tensor]) -> None:
    assert objects_are_equal(func(torch.tensor([[2.0]])), torch.tensor([[2.0]]))


@pytest.mark.parametrize("func", CUM_FUNCS)
def test_cum_does_not_modify_input(func: Callable[[torch.Tensor], torch.Tensor]) -> None:
    tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    func(tensor)
    assert objects_are_equal(tensor, torch.tensor([[1.0, 2.0], [3.0, 4.0]]))


@pytest.mark.parametrize("func", [cumprod_along_seq, cumsum_along_seq])
def test_cum_seq_1d_raises(func: Callable[[torch.Tensor], torch.Tensor]) -> None:
    with pytest.raises(IndexError, match=r"Dimension out of range"):
        func(torch.ones(3))


def test_cumsum_along_batch_3d() -> None:
    assert objects_are_equal(
        cumsum_along_batch(torch.ones(3, 2, 2)),
        torch.tensor(
            [[[1.0, 1.0], [1.0, 1.0]], [[2.0, 2.0], [2.0, 2.0]], [[3.0, 3.0], [3.0, 3.0]]]
        ),
    )


def test_cumsum_along_seq_3d() -> None:
    assert objects_are_equal(
        cumsum_along_seq(torch.ones(1, 3, 2)),
        torch.tensor([[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]]),
    )


def test_cumprod_along_batch_negative_values() -> None:
    assert objects_are_equal(
        cumprod_along_batch(torch.tensor([-1.0, 2.0, -3.0])), torch.tensor([-1.0, -2.0, 6.0])
    )


def test_cumsum_along_batch_nan_propagates() -> None:
    assert objects_are_equal(
        cumsum_along_batch(torch.tensor([1.0, float("nan"), 2.0])),
        torch.tensor([1.0, float("nan"), float("nan")]),
        equal_nan=True,
    )


def test_cumsum_along_batch_bool_becomes_long() -> None:
    assert objects_are_equal(
        cumsum_along_batch(torch.tensor([True, True, False])), torch.tensor([1, 2, 2])
    )

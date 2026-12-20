from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import torch
from coola.equality import objects_are_equal

from batchtensor.nested import index_select_along_batch, index_select_along_seq

if TYPE_CHECKING:
    from collections.abc import Callable

INDEX_DTYPES = [torch.int, torch.long]

##############################################
#     Tests for index_select_along_batch     #
##############################################


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_index_select_along_batch_tensor(dtype: torch.dtype) -> None:
    assert objects_are_equal(
        index_select_along_batch(
            torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
            torch.tensor([4, 3, 2, 1, 0], dtype=dtype),
        ),
        torch.tensor([[8, 9], [6, 7], [4, 5], [2, 3], [0, 1]]),
    )


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_index_select_along_batch_dict(dtype: torch.dtype) -> None:
    assert objects_are_equal(
        index_select_along_batch(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([[5], [4], [3], [2], [1]]),
            },
            torch.tensor([4, 3, 2, 1, 0], dtype=dtype),
        ),
        {
            "a": torch.tensor([[8, 9], [6, 7], [4, 5], [2, 3], [0, 1]]),
            "b": torch.tensor([[1], [2], [3], [4], [5]]),
        },
    )


############################################
#     Tests for index_select_along_seq     #
############################################


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_index_select_along_seq_tensor(dtype: torch.dtype) -> None:
    assert objects_are_equal(
        index_select_along_seq(
            torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
            torch.tensor([4, 3, 2, 1, 0], dtype=dtype),
        ),
        torch.tensor([[4, 3, 2, 1, 0], [9, 8, 7, 6, 5]]),
    )


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_index_select_along_seq_dict(dtype: torch.dtype) -> None:
    assert objects_are_equal(
        index_select_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
                "b": torch.tensor([[5, 4, 3, 2, 1]]),
            },
            torch.tensor([4, 3, 2, 1, 0], dtype=dtype),
        ),
        {
            "a": torch.tensor([[4, 3, 2, 1, 0], [9, 8, 7, 6, 5]]),
            "b": torch.tensor([[1, 2, 3, 4, 5]]),
        },
    )


#####################################
#     Tests for the edge cases      #
#####################################

INDEX_FUNCS = [index_select_along_batch, index_select_along_seq]


@pytest.mark.parametrize("func", INDEX_FUNCS)
def test_index_select_empty_dict(func: Callable[[Any, torch.Tensor], Any]) -> None:
    assert func({}, torch.tensor([0])) == {}


@pytest.mark.parametrize("func", INDEX_FUNCS)
def test_index_select_non_tensor_leaf_raises(func: Callable[[Any, torch.Tensor], Any]) -> None:
    with pytest.raises(TypeError, match=r"Expected a torch.Tensor leaf but received str"):
        func({"a": torch.ones(3, 3), "b": "abc"}, torch.tensor([0]))


@pytest.mark.parametrize("func", INDEX_FUNCS)
def test_index_select_out_of_range_raises(func: Callable[[Any, torch.Tensor], Any]) -> None:
    with pytest.raises((IndexError, RuntimeError), match=r"out of"):
        func({"a": torch.ones(3, 3)}, torch.tensor([3]))


def test_index_select_along_batch_repeated_and_reordered_indices() -> None:
    assert objects_are_equal(
        index_select_along_batch({"a": torch.arange(6).reshape(3, 2)}, torch.tensor([2, 0, 0])),
        {"a": torch.tensor([[4, 5], [0, 1], [0, 1]])},
    )


def test_index_select_along_batch_empty_index() -> None:
    assert objects_are_equal(
        index_select_along_batch(
            [torch.arange(6).reshape(3, 2)], torch.tensor([], dtype=torch.long)
        ),
        [torch.zeros(0, 2, dtype=torch.long)],
    )


def test_index_select_along_batch_does_not_modify_input() -> None:
    data = {"a": torch.arange(6).reshape(3, 2)}
    index_select_along_batch(data, torch.tensor([2, 0]))
    assert objects_are_equal(data, {"a": torch.arange(6).reshape(3, 2)})


def test_index_select_along_seq_nested_containers() -> None:
    assert objects_are_equal(
        index_select_along_seq(
            {"a": [torch.arange(6).reshape(2, 3)], "b": (torch.arange(4).reshape(2, 2),)},
            torch.tensor([1]),
        ),
        {"a": [torch.tensor([[1], [4]])], "b": (torch.tensor([[1], [3]]),)},
    )

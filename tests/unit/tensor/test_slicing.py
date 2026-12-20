from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal

from batchtensor.tensor import (
    chunk_along_batch,
    chunk_along_seq,
    select_along_batch,
    select_along_seq,
    slice_along_batch,
    slice_along_seq,
    split_along_batch,
    split_along_seq,
)

if TYPE_CHECKING:
    from collections.abc import Callable

INDEX_DTYPES = [torch.int, torch.long]

#######################################
#     Tests for chunk_along_batch     #
#######################################


def test_chunk_along_batch_chunks_3() -> None:
    assert objects_are_equal(
        chunk_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), chunks=3),
        (
            torch.tensor([[0, 1], [2, 3]]),
            torch.tensor([[4, 5], [6, 7]]),
            torch.tensor([[8, 9]]),
        ),
    )


def test_chunk_along_batch_chunks_5() -> None:
    assert objects_are_equal(
        chunk_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), chunks=5),
        (
            torch.tensor([[0, 1]]),
            torch.tensor([[2, 3]]),
            torch.tensor([[4, 5]]),
            torch.tensor([[6, 7]]),
            torch.tensor([[8, 9]]),
        ),
    )


#####################################
#     Tests for chunk_along_seq     #
#####################################


def test_chunk_along_seq_chunks_3() -> None:
    assert objects_are_equal(
        chunk_along_seq(torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]), chunks=3),
        (
            torch.tensor([[0, 1], [5, 6]]),
            torch.tensor([[2, 3], [7, 8]]),
            torch.tensor([[4], [9]]),
        ),
    )


def test_chunk_along_seq_chunks_5() -> None:
    assert objects_are_equal(
        chunk_along_seq(torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]), chunks=5),
        (
            torch.tensor([[0], [5]]),
            torch.tensor([[1], [6]]),
            torch.tensor([[2], [7]]),
            torch.tensor([[3], [8]]),
            torch.tensor([[4], [9]]),
        ),
    )


########################################
#     Tests for select_along_batch     #
########################################


def test_select_along_batch() -> None:
    assert objects_are_equal(
        select_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), index=2),
        torch.tensor([4, 5]),
    )


######################################
#     Tests for select_along_seq     #
######################################


def test_select_along_seq() -> None:
    assert objects_are_equal(
        select_along_seq(torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]), index=2),
        torch.tensor([2, 7]),
    )


#######################################
#     Tests for slice_along_batch     #
#######################################


def test_slice_along_batch() -> None:
    assert objects_are_equal(
        slice_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]])),
        torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
    )


def test_slice_along_batch_start_2() -> None:
    assert objects_are_equal(
        slice_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), start=2),
        torch.tensor([[4, 5], [6, 7], [8, 9]]),
    )


def test_slice_along_batch_stop_3() -> None:
    assert objects_are_equal(
        slice_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), stop=3),
        torch.tensor([[0, 1], [2, 3], [4, 5]]),
    )


def test_slice_along_batch_stop_100() -> None:
    assert objects_are_equal(
        slice_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), stop=100),
        torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
    )


def test_slice_along_batch_step_2() -> None:
    assert objects_are_equal(
        slice_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), step=2),
        torch.tensor([[0, 1], [4, 5], [8, 9]]),
    )


def test_slice_along_batch_start_1_stop_4_step_2() -> None:
    assert objects_are_equal(
        slice_along_batch(
            torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), start=1, stop=4, step=2
        ),
        torch.tensor([[2, 3], [6, 7]]),
    )


#####################################
#     Tests for slice_along_seq     #
#####################################


def test_slice_along_seq() -> None:
    assert objects_are_equal(
        slice_along_seq(torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]])),
        torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]),
    )


def test_slice_along_seq_start_2() -> None:
    assert objects_are_equal(
        slice_along_seq(torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]), start=2),
        torch.tensor([[2, 3, 4], [7, 6, 5]]),
    )


def test_slice_along_seq_stop_3() -> None:
    assert objects_are_equal(
        slice_along_seq(torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]), stop=3),
        torch.tensor([[0, 1, 2], [9, 8, 7]]),
    )


def test_slice_along_seq_stop_100() -> None:
    assert objects_are_equal(
        slice_along_seq(torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]), stop=100),
        torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]),
    )


def test_slice_along_seq_step_2() -> None:
    assert objects_are_equal(
        slice_along_seq(torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]), step=2),
        torch.tensor([[0, 2, 4], [9, 7, 5]]),
    )


def test_slice_along_seq_start_1_stop_4_step_2() -> None:
    assert objects_are_equal(
        slice_along_seq(torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]), start=1, stop=4, step=2),
        torch.tensor([[1, 3], [6, 8]]),
    )


#######################################
#     Tests for split_along_batch     #
#######################################


def test_split_along_batch_split_size_1() -> None:
    assert objects_are_equal(
        split_along_batch(
            torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), split_size_or_sections=1
        ),
        (
            torch.tensor([[0, 1]]),
            torch.tensor([[2, 3]]),
            torch.tensor([[4, 5]]),
            torch.tensor([[6, 7]]),
            torch.tensor([[8, 9]]),
        ),
    )


def test_split_along_batch_split_size_2() -> None:
    assert objects_are_equal(
        split_along_batch(
            torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), split_size_or_sections=2
        ),
        (
            torch.tensor([[0, 1], [2, 3]]),
            torch.tensor([[4, 5], [6, 7]]),
            torch.tensor([[8, 9]]),
        ),
    )


def test_split_along_batch_split_size_list() -> None:
    assert objects_are_equal(
        split_along_batch(
            torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), split_size_or_sections=[2, 2, 1]
        ),
        (
            torch.tensor([[0, 1], [2, 3]]),
            torch.tensor([[4, 5], [6, 7]]),
            torch.tensor([[8, 9]]),
        ),
    )


#####################################
#     Tests for split_along_seq     #
#####################################


def test_split_along_seq_split_size_1() -> None:
    assert objects_are_equal(
        split_along_seq(torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]), split_size_or_sections=1),
        (
            torch.tensor([[0], [5]]),
            torch.tensor([[1], [6]]),
            torch.tensor([[2], [7]]),
            torch.tensor([[3], [8]]),
            torch.tensor([[4], [9]]),
        ),
    )


def test_split_along_seq_split_size_2() -> None:
    assert objects_are_equal(
        split_along_seq(torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]), split_size_or_sections=2),
        (
            torch.tensor([[0, 1], [5, 6]]),
            torch.tensor([[2, 3], [7, 8]]),
            torch.tensor([[4], [9]]),
        ),
    )


def test_split_along_seq_split_size_list() -> None:
    assert objects_are_equal(
        split_along_seq(
            torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]), split_size_or_sections=[2, 2, 1]
        ),
        (
            torch.tensor([[0, 1], [5, 6]]),
            torch.tensor([[2, 3], [7, 8]]),
            torch.tensor([[4], [9]]),
        ),
    )


###########################################
#     Tests for invalid slicing sizes     #
###########################################


@pytest.mark.parametrize("func", [chunk_along_batch, chunk_along_seq])
def test_chunk_chunks_0_raises(func: Callable) -> None:
    with pytest.raises(RuntimeError, match="chunks"):
        func(torch.ones(2, 3), chunks=0)


@pytest.mark.parametrize("func", [split_along_batch, split_along_seq])
def test_split_split_size_0_raises(func: Callable) -> None:
    with pytest.raises(RuntimeError, match="split_size"):
        func(torch.ones(2, 3), split_size_or_sections=0)


@pytest.mark.parametrize("func", [slice_along_batch, slice_along_seq])
def test_slice_step_0_raises(func: Callable) -> None:
    with pytest.raises(ValueError, match="slice step cannot be zero"):
        func(torch.ones(2, 3), step=0)


def test_slice_along_batch_start_after_stop_is_empty() -> None:
    assert objects_are_equal(
        slice_along_batch(torch.arange(6).view(3, 2), start=2, stop=1),
        torch.zeros(0, 2, dtype=torch.long),
    )


def test_slice_along_seq_negative_start() -> None:
    assert objects_are_equal(
        slice_along_seq(torch.tensor([[0, 1, 2], [3, 4, 5]]), start=-1),
        torch.tensor([[2], [5]]),
    )


#####################################
#     Tests for the edge cases      #
#####################################


def test_select_along_batch_negative_index() -> None:
    assert objects_are_equal(
        select_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5]]), index=-1), torch.tensor([4, 5])
    )


def test_select_along_seq_negative_index() -> None:
    assert objects_are_equal(
        select_along_seq(torch.tensor([[0, 1, 2], [3, 4, 5]]), index=-1), torch.tensor([2, 5])
    )


def test_select_along_batch_out_of_range_raises() -> None:
    with pytest.raises(IndexError, match=r"index 3 is out of bounds for dimension 0 with size 3"):
        select_along_batch(torch.ones(3, 2), index=3)


def test_select_along_seq_out_of_range_raises() -> None:
    with pytest.raises(IndexError, match=r"index 2 is out of bounds for dimension 1 with size 2"):
        select_along_seq(torch.ones(3, 2), index=2)


def test_select_along_batch_removes_batch_dim() -> None:
    assert select_along_batch(torch.ones(3, 2, 4), index=0).shape == (2, 4)


def test_select_along_seq_removes_seq_dim() -> None:
    assert select_along_seq(torch.ones(3, 2, 4), index=0).shape == (3, 4)


def test_select_along_seq_1d_raises() -> None:
    with pytest.raises(IndexError, match=r"too many indices for tensor of dimension 1"):
        select_along_seq(torch.ones(3), index=0)


def test_chunk_along_batch_chunks_larger_than_batch() -> None:
    assert objects_are_equal(
        chunk_along_batch(torch.tensor([[0], [1]]), chunks=5),
        (torch.tensor([[0]]), torch.tensor([[1]])),
    )


def test_chunk_along_seq_chunks_larger_than_seq() -> None:
    assert objects_are_equal(
        chunk_along_seq(torch.tensor([[0, 1]]), chunks=5),
        (torch.tensor([[0]]), torch.tensor([[1]])),
    )


def test_chunk_along_batch_chunks_1_returns_whole_tensor() -> None:
    assert objects_are_equal(
        chunk_along_batch(torch.tensor([[0], [1]]), chunks=1), (torch.tensor([[0], [1]]),)
    )


def test_split_along_batch_split_size_larger_than_batch() -> None:
    assert objects_are_equal(
        split_along_batch(torch.tensor([[0], [1]]), split_size_or_sections=10),
        (torch.tensor([[0], [1]]),),
    )


def test_split_along_seq_sections_not_matching_size_raises() -> None:
    with pytest.raises(RuntimeError, match=r"split_with_sizes expects split_sizes to sum exactly"):
        split_along_seq(torch.ones(2, 4), split_size_or_sections=[1, 1])


def test_slice_along_seq_step_larger_than_size() -> None:
    assert objects_are_equal(
        slice_along_seq(torch.tensor([[0, 1, 2], [3, 4, 5]]), step=5), torch.tensor([[0], [3]])
    )


def test_slice_along_batch_empty_result_keeps_trailing_shape() -> None:
    assert slice_along_batch(torch.ones(3, 2), start=5).shape == (0, 2)


def test_slice_along_batch_returns_view() -> None:
    tensor = torch.zeros(3, 2)
    slice_along_batch(tensor, start=1)[0, 0] = 5.0
    assert tensor[1, 0].item() == 5.0

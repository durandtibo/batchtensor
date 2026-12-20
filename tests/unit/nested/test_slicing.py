from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest
import torch
from coola.equality import objects_are_equal

from batchtensor.nested import (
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
    from batchtensor.nested import NestedTensor

INDEX_DTYPES = [torch.int, torch.long]

#######################################
#     Tests for chunk_along_batch     #
#######################################


def test_chunk_along_batch_chunks_3() -> None:
    assert objects_are_equal(
        chunk_along_batch(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([4, 3, 2, 1, 0]),
            },
            chunks=3,
        ),
        (
            {"a": torch.tensor([[0, 1], [2, 3]]), "b": torch.tensor([4, 3])},
            {"a": torch.tensor([[4, 5], [6, 7]]), "b": torch.tensor([2, 1])},
            {"a": torch.tensor([[8, 9]]), "b": torch.tensor([0])},
        ),
    )


def test_chunk_along_batch_chunks_5() -> None:
    assert objects_are_equal(
        chunk_along_batch(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([4, 3, 2, 1, 0]),
            },
            chunks=5,
        ),
        (
            {"a": torch.tensor([[0, 1]]), "b": torch.tensor([4])},
            {"a": torch.tensor([[2, 3]]), "b": torch.tensor([3])},
            {"a": torch.tensor([[4, 5]]), "b": torch.tensor([2])},
            {"a": torch.tensor([[6, 7]]), "b": torch.tensor([1])},
            {"a": torch.tensor([[8, 9]]), "b": torch.tensor([0])},
        ),
    )


#####################################
#     Tests for chunk_along_seq     #
#####################################


def test_chunk_along_seq_chunks_3() -> None:
    assert objects_are_equal(
        chunk_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            },
            chunks=3,
        ),
        (
            {"a": torch.tensor([[0, 1], [5, 6]]), "b": torch.tensor([[4, 3]])},
            {"a": torch.tensor([[2, 3], [7, 8]]), "b": torch.tensor([[2, 1]])},
            {"a": torch.tensor([[4], [9]]), "b": torch.tensor([[0]])},
        ),
    )


def test_chunk_along_seq_chunks_5() -> None:
    assert objects_are_equal(
        chunk_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            },
            chunks=5,
        ),
        (
            {"a": torch.tensor([[0], [5]]), "b": torch.tensor([[4]])},
            {"a": torch.tensor([[1], [6]]), "b": torch.tensor([[3]])},
            {"a": torch.tensor([[2], [7]]), "b": torch.tensor([[2]])},
            {"a": torch.tensor([[3], [8]]), "b": torch.tensor([[1]])},
            {"a": torch.tensor([[4], [9]]), "b": torch.tensor([[0]])},
        ),
    )


########################################
#     Tests for select_along_batch     #
########################################


def test_select_along_batch_tensor() -> None:
    assert objects_are_equal(
        select_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), index=2),
        torch.tensor([4, 5]),
    )


def test_select_along_batch_dict() -> None:
    assert objects_are_equal(
        select_along_batch(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([4, 3, 2, 1, 0]),
            },
            index=2,
        ),
        {"a": torch.tensor([4, 5]), "b": torch.tensor(2)},
    )


def test_select_along_batch_nested() -> None:
    assert objects_are_equal(
        select_along_batch(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([4, 3, 2, 1, 0]),
                "list": [torch.tensor([[5], [6], [7], [8], [9]])],
                "dict": {"c": torch.ones(5, 2)},
            },
            index=2,
        ),
        {
            "a": torch.tensor([4, 5]),
            "b": torch.tensor(2),
            "list": [torch.tensor([7])],
            "dict": {"c": torch.tensor([1.0, 1.0])},
        },
    )


######################################
#     Tests for select_along_seq     #
######################################


def test_select_along_seq_tensor() -> None:
    assert objects_are_equal(
        select_along_seq(torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]), index=2),
        torch.tensor([2, 7]),
    )


def test_select_along_seq_dict() -> None:
    assert objects_are_equal(
        select_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            },
            index=2,
        ),
        {"a": torch.tensor([2, 7]), "b": torch.tensor([2])},
    )


def test_select_along_seq_nested() -> None:
    assert objects_are_equal(
        select_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
                "list": [torch.tensor([[5, 6, 7, 8, 9]])],
                "dict": {"c": torch.ones(2, 5)},
            },
            index=2,
        ),
        {
            "a": torch.tensor([2, 7]),
            "b": torch.tensor([2]),
            "list": [torch.tensor([7])],
            "dict": {"c": torch.tensor([1.0, 1.0])},
        },
    )


#######################################
#     Tests for slice_along_batch     #
#######################################


def test_slice_along_batch_tensor() -> None:
    assert objects_are_equal(
        slice_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]])),
        torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
    )


def test_slice_along_batch_tensor_start_2() -> None:
    assert objects_are_equal(
        slice_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), start=2),
        torch.tensor([[4, 5], [6, 7], [8, 9]]),
    )


def test_slice_along_batch_tensor_stop_3() -> None:
    assert objects_are_equal(
        slice_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), stop=3),
        torch.tensor([[0, 1], [2, 3], [4, 5]]),
    )


def test_slice_along_batch_tensor_stop_100() -> None:
    assert objects_are_equal(
        slice_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), stop=100),
        torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
    )


def test_slice_along_batch_tensor_step_2() -> None:
    assert objects_are_equal(
        slice_along_batch(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), step=2),
        torch.tensor([[0, 1], [4, 5], [8, 9]]),
    )


def test_slice_along_batch_tensor_start_1_stop_4_step_2() -> None:
    assert objects_are_equal(
        slice_along_batch(
            torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), start=1, stop=4, step=2
        ),
        torch.tensor([[2, 3], [6, 7]]),
    )


def test_slice_along_batch_dict() -> None:
    assert objects_are_equal(
        slice_along_batch(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([4, 3, 2, 1, 0]),
            }
        ),
        {
            "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
            "b": torch.tensor([4, 3, 2, 1, 0]),
        },
    )


def test_slice_along_batch_dict_start_2() -> None:
    assert objects_are_equal(
        slice_along_batch(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([4, 3, 2, 1, 0]),
            },
            start=2,
        ),
        {"a": torch.tensor([[4, 5], [6, 7], [8, 9]]), "b": torch.tensor([2, 1, 0])},
    )


def test_slice_along_batch_dict_stop_3() -> None:
    assert objects_are_equal(
        slice_along_batch(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([4, 3, 2, 1, 0]),
            },
            stop=3,
        ),
        {"a": torch.tensor([[0, 1], [2, 3], [4, 5]]), "b": torch.tensor([4, 3, 2])},
    )


def test_slice_along_batch_dict_stop_100() -> None:
    assert objects_are_equal(
        slice_along_batch(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([4, 3, 2, 1, 0]),
            },
            stop=100,
        ),
        {
            "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
            "b": torch.tensor([4, 3, 2, 1, 0]),
        },
    )


def test_slice_along_batch_dict_step_2() -> None:
    assert objects_are_equal(
        slice_along_batch(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([4, 3, 2, 1, 0]),
            },
            step=2,
        ),
        {"a": torch.tensor([[0, 1], [4, 5], [8, 9]]), "b": torch.tensor([4, 2, 0])},
    )


def test_slice_along_batch_dict_start_1_stop_4_step_2() -> None:
    assert objects_are_equal(
        slice_along_batch(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([4, 3, 2, 1, 0]),
            },
            start=1,
            stop=4,
            step=2,
        ),
        {"a": torch.tensor([[2, 3], [6, 7]]), "b": torch.tensor([3, 1])},
    )


#####################################
#     Tests for slice_along_seq     #
#####################################


def test_slice_along_seq_tensor() -> None:
    assert objects_are_equal(
        slice_along_seq(torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]])),
        torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]),
    )


def test_slice_along_seq_tensor_start_2() -> None:
    assert objects_are_equal(
        slice_along_seq(torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]), start=2),
        torch.tensor([[2, 3, 4], [7, 6, 5]]),
    )


def test_slice_along_seq_tensor_stop_3() -> None:
    assert objects_are_equal(
        slice_along_seq(torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]), stop=3),
        torch.tensor([[0, 1, 2], [9, 8, 7]]),
    )


def test_slice_along_seq_tensor_stop_100() -> None:
    assert objects_are_equal(
        slice_along_seq(torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]), stop=100),
        torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]),
    )


def test_slice_along_seq_tensor_step_2() -> None:
    assert objects_are_equal(
        slice_along_seq(torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]), step=2),
        torch.tensor([[0, 2, 4], [9, 7, 5]]),
    )


def test_slice_along_seq_tensor_start_1_stop_4_step_2() -> None:
    assert objects_are_equal(
        slice_along_seq(torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]), start=1, stop=4, step=2),
        torch.tensor([[1, 3], [6, 8]]),
    )


def test_slice_along_seq_dict() -> None:
    assert objects_are_equal(
        slice_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            }
        ),
        {
            "a": torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]),
            "b": torch.tensor([[4, 3, 2, 1, 0]]),
        },
    )


def test_slice_along_seq_dict_start_2() -> None:
    assert objects_are_equal(
        slice_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            },
            start=2,
        ),
        {
            "a": torch.tensor([[2, 3, 4], [7, 6, 5]]),
            "b": torch.tensor([[2, 1, 0]]),
        },
    )


def test_slice_along_seq_dict_stop_3() -> None:
    assert objects_are_equal(
        slice_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            },
            stop=3,
        ),
        {
            "a": torch.tensor([[0, 1, 2], [9, 8, 7]]),
            "b": torch.tensor([[4, 3, 2]]),
        },
    )


def test_slice_along_seq_dict_stop_100() -> None:
    assert objects_are_equal(
        slice_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            },
            stop=100,
        ),
        {
            "a": torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]),
            "b": torch.tensor([[4, 3, 2, 1, 0]]),
        },
    )


def test_slice_along_seq_dict_step_2() -> None:
    assert objects_are_equal(
        slice_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            },
            step=2,
        ),
        {"a": torch.tensor([[0, 2, 4], [9, 7, 5]]), "b": torch.tensor([[4, 2, 0]])},
    )


def test_slice_along_seq_dict_start_1_stop_4_step_2() -> None:
    assert objects_are_equal(
        slice_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            },
            start=1,
            stop=4,
            step=2,
        ),
        {"a": torch.tensor([[1, 3], [8, 6]]), "b": torch.tensor([[3, 1]])},
    )


#######################################
#     Tests for split_along_batch     #
#######################################


def test_split_along_batch_split_size_1() -> None:
    assert objects_are_equal(
        split_along_batch(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([4, 3, 2, 1, 0]),
            },
            split_size_or_sections=1,
        ),
        (
            {"a": torch.tensor([[0, 1]]), "b": torch.tensor([4])},
            {"a": torch.tensor([[2, 3]]), "b": torch.tensor([3])},
            {"a": torch.tensor([[4, 5]]), "b": torch.tensor([2])},
            {"a": torch.tensor([[6, 7]]), "b": torch.tensor([1])},
            {"a": torch.tensor([[8, 9]]), "b": torch.tensor([0])},
        ),
    )


def test_split_along_batch_split_size_2() -> None:
    assert objects_are_equal(
        split_along_batch(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([4, 3, 2, 1, 0]),
            },
            split_size_or_sections=2,
        ),
        (
            {"a": torch.tensor([[0, 1], [2, 3]]), "b": torch.tensor([4, 3])},
            {"a": torch.tensor([[4, 5], [6, 7]]), "b": torch.tensor([2, 1])},
            {"a": torch.tensor([[8, 9]]), "b": torch.tensor([0])},
        ),
    )


def test_split_along_batch_split_size_list() -> None:
    assert objects_are_equal(
        split_along_batch(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([4, 3, 2, 1, 0]),
            },
            split_size_or_sections=[2, 2, 1],
        ),
        (
            {"a": torch.tensor([[0, 1], [2, 3]]), "b": torch.tensor([4, 3])},
            {"a": torch.tensor([[4, 5], [6, 7]]), "b": torch.tensor([2, 1])},
            {"a": torch.tensor([[8, 9]]), "b": torch.tensor([0])},
        ),
    )


#####################################
#     Tests for split_along_seq     #
#####################################


def test_split_along_seq_split_size_1() -> None:
    assert objects_are_equal(
        split_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            },
            split_size_or_sections=1,
        ),
        (
            {"a": torch.tensor([[0], [5]]), "b": torch.tensor([[4]])},
            {"a": torch.tensor([[1], [6]]), "b": torch.tensor([[3]])},
            {"a": torch.tensor([[2], [7]]), "b": torch.tensor([[2]])},
            {"a": torch.tensor([[3], [8]]), "b": torch.tensor([[1]])},
            {"a": torch.tensor([[4], [9]]), "b": torch.tensor([[0]])},
        ),
    )


def test_split_along_seq_split_size_2() -> None:
    assert objects_are_equal(
        split_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            },
            split_size_or_sections=2,
        ),
        (
            {"a": torch.tensor([[0, 1], [5, 6]]), "b": torch.tensor([[4, 3]])},
            {"a": torch.tensor([[2, 3], [7, 8]]), "b": torch.tensor([[2, 1]])},
            {"a": torch.tensor([[4], [9]]), "b": torch.tensor([[0]])},
        ),
    )


def test_split_along_seq_split_size_list() -> None:
    assert objects_are_equal(
        split_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            },
            split_size_or_sections=[2, 2, 1],
        ),
        (
            {"a": torch.tensor([[0, 1], [5, 6]]), "b": torch.tensor([[4, 3]])},
            {"a": torch.tensor([[2, 3], [7, 8]]), "b": torch.tensor([[2, 1]])},
            {"a": torch.tensor([[4], [9]]), "b": torch.tensor([[0]])},
        ),
    )


def test_chunk_along_batch_nested() -> None:
    data: NestedTensor = {"a": torch.arange(4), "b": [torch.arange(4), (torch.arange(4),)]}
    out = cast("Any", chunk_along_batch(data, chunks=2))
    assert len(out) == 2
    assert out[1]["a"].tolist() == [2, 3]
    assert isinstance(out[0]["b"], list)
    assert out[1]["b"][1][0].tolist() == [2, 3]


def test_split_along_seq_list() -> None:
    out = cast("Any", split_along_seq([torch.ones(2, 4), torch.ones(2, 4)], 2))
    assert len(out) == 2
    assert out[0][1].shape == (2, 2)


def test_split_along_batch_empty() -> None:
    with pytest.raises(ValueError, match="does not contain any tensor"):
        split_along_batch({}, 2)


#####################################
#     Tests for the edge cases      #
#####################################


def test_select_along_batch_non_tensor_leaf_raises() -> None:
    data: Any = {"a": torch.ones(2, 2), "b": 1}
    with pytest.raises(TypeError, match=r"Expected a torch.Tensor leaf but received int"):
        select_along_batch(data, index=0)


def test_select_along_seq_out_of_range_raises() -> None:
    with pytest.raises(IndexError, match=r"index 5 is out of bounds for dimension 1 with size 2"):
        select_along_seq({"a": torch.ones(2, 2)}, index=5)


def test_select_along_batch_negative_index() -> None:
    assert objects_are_equal(
        select_along_batch({"a": torch.arange(6).reshape(3, 2)}, index=-1),
        {"a": torch.tensor([4, 5])},
    )


def test_select_along_batch_empty_dict() -> None:
    assert select_along_batch({}, index=0) == {}


def test_slice_along_batch_non_tensor_leaf_raises() -> None:
    data: Any = {"a": 1}
    with pytest.raises(TypeError, match=r"Expected a torch.Tensor leaf but received int"):
        slice_along_batch(data)


def test_slice_along_seq_empty_dict() -> None:
    assert slice_along_seq({}, start=1) == {}


def test_slice_along_batch_does_not_modify_input() -> None:
    data = {"a": torch.arange(6).reshape(3, 2)}
    slice_along_batch(data, start=1)
    assert objects_are_equal(data, {"a": torch.arange(6).reshape(3, 2)})


def test_slice_along_seq_list_of_tensors() -> None:
    assert objects_are_equal(
        slice_along_seq([torch.arange(6).reshape(2, 3)], stop=2), [torch.tensor([[0, 1], [3, 4]])]
    )


def test_chunk_along_seq_empty_raises() -> None:
    with pytest.raises(ValueError, match=r"Cannot split data that does not contain any tensor"):
        chunk_along_seq({}, chunks=2)


def test_chunk_along_batch_non_tensor_leaf_raises() -> None:
    data: Any = {"a": 1}
    with pytest.raises(TypeError, match=r"Expected a torch.Tensor leaf but received int"):
        chunk_along_batch(data, chunks=2)


def test_chunk_along_batch_leaves_with_different_batch_sizes_raise() -> None:
    with pytest.raises(ValueError, match=r"same number of pieces"):
        chunk_along_batch({"a": torch.ones(4, 1), "b": torch.ones(3)}, chunks=3)


def test_chunk_along_seq_dict() -> None:
    assert objects_are_equal(
        chunk_along_seq({"a": torch.arange(6).reshape(2, 3)}, chunks=2),
        ({"a": torch.tensor([[0, 1], [3, 4]])}, {"a": torch.tensor([[2], [5]])}),
    )


def test_chunk_along_batch_chunks_larger_than_batch() -> None:
    assert objects_are_equal(
        chunk_along_batch({"a": torch.tensor([[0], [1]])}, chunks=5),
        ({"a": torch.tensor([[0]])}, {"a": torch.tensor([[1]])}),
    )


def test_split_along_seq_sections_not_matching_size_raises() -> None:
    with pytest.raises(RuntimeError, match=r"split_with_sizes expects split_sizes to sum exactly"):
        split_along_seq({"a": torch.ones(2, 4)}, split_size_or_sections=[1, 1])


def test_split_along_batch_leaves_with_different_batch_sizes_raise() -> None:
    with pytest.raises(ValueError, match=r"same number of pieces"):
        split_along_batch({"a": torch.ones(2, 4), "b": torch.ones(3)}, split_size_or_sections=1)

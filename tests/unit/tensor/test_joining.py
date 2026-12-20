from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal

from batchtensor.tensor import (
    cat_along_batch,
    cat_along_seq,
    repeat_along_batch,
    repeat_along_seq,
    stack_along_batch,
    stack_along_seq,
)

if TYPE_CHECKING:
    from collections.abc import Callable

#####################################
#     Tests for cat_along_batch     #
#####################################


@pytest.mark.parametrize(
    "tensors",
    [
        [torch.tensor([[0, 1, 2], [4, 5, 6]]), torch.tensor([[10, 11, 12], [13, 14, 15]])],
        (torch.tensor([[0, 1, 2], [4, 5, 6]]), torch.tensor([[10, 11, 12], [13, 14, 15]])),
        [
            torch.tensor([[0, 1, 2], [4, 5, 6]]),
            torch.tensor([[10, 11, 12]]),
            torch.tensor([[13, 14, 15]]),
        ],
        [
            torch.tensor([[0, 1, 2], [4, 5, 6]]),
            torch.ones(0, 3, dtype=torch.long),
            torch.tensor([[10, 11, 12], [13, 14, 15]]),
        ],
    ],
)
def test_cat_along_batch(tensors: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> None:
    assert objects_are_equal(
        cat_along_batch(tensors),
        torch.tensor([[0, 1, 2], [4, 5, 6], [10, 11, 12], [13, 14, 15]]),
    )


###################################
#     Tests for cat_along_seq     #
###################################


@pytest.mark.parametrize(
    "tensors",
    [
        [torch.tensor([[0, 1, 2], [4, 5, 6]]), torch.tensor([[10, 11, 12], [13, 14, 15]])],
        (torch.tensor([[0, 1, 2], [4, 5, 6]]), torch.tensor([[10, 11, 12], [13, 14, 15]])),
        [
            torch.tensor([[0, 1, 2], [4, 5, 6]]),
            torch.tensor([[10, 11], [13, 14]]),
            torch.tensor([[12], [15]]),
        ],
        [
            torch.tensor([[0, 1, 2], [4, 5, 6]]),
            torch.ones(2, 0, dtype=torch.long),
            torch.tensor([[10, 11, 12], [13, 14, 15]]),
        ],
    ],
)
def test_cat_along_seq(tensors: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> None:
    assert objects_are_equal(
        cat_along_seq(tensors),
        torch.tensor([[0, 1, 2, 10, 11, 12], [4, 5, 6, 13, 14, 15]]),
    )


######################################
#     Tests for repeat_along_seq     #
######################################


def test_repeat_along_seq_repeats_0() -> None:
    assert objects_are_equal(
        repeat_along_seq(
            torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0, 9.0]]), repeats=0
        ),
        torch.zeros(2, 0),
    )


def test_repeat_along_seq_repeats_1() -> None:
    assert objects_are_equal(
        repeat_along_seq(torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]), repeats=1),
        torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
    )


def test_repeat_along_seq_repeats_2() -> None:
    assert objects_are_equal(
        repeat_along_seq(torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]), repeats=2),
        torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4], [5, 6, 7, 8, 9, 5, 6, 7, 8, 9]]),
    )


def test_repeat_along_seq_repeats_3d() -> None:
    assert objects_are_equal(
        repeat_along_seq(
            torch.tensor(
                [
                    [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],
                    [[10, 11], [12, 13], [14, 15], [16, 17], [18, 19]],
                ]
            ),
            repeats=2,
        ),
        torch.tensor(
            [
                [
                    [0, 1],
                    [2, 3],
                    [4, 5],
                    [6, 7],
                    [8, 9],
                    [0, 1],
                    [2, 3],
                    [4, 5],
                    [6, 7],
                    [8, 9],
                ],
                [
                    [10, 11],
                    [12, 13],
                    [14, 15],
                    [16, 17],
                    [18, 19],
                    [10, 11],
                    [12, 13],
                    [14, 15],
                    [16, 17],
                    [18, 19],
                ],
            ]
        ),
    )


#######################################
#     Tests for stack_along_batch     #
#######################################


def test_stack_along_batch() -> None:
    assert objects_are_equal(
        stack_along_batch([torch.tensor([0, 1, 2]), torch.tensor([3, 4, 5])]),
        torch.tensor([[0, 1, 2], [3, 4, 5]]),
    )


def test_stack_along_batch_tuple() -> None:
    assert objects_are_equal(
        stack_along_batch((torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([4, 5]))),
        torch.tensor([[0, 1], [2, 3], [4, 5]]),
    )


#####################################
#     Tests for stack_along_seq     #
#####################################


def test_stack_along_seq() -> None:
    assert objects_are_equal(
        stack_along_seq([torch.tensor([0, 1]), torch.tensor([2, 3])]),
        torch.tensor([[0, 2], [1, 3]]),
    )


def test_stack_along_seq_tuple() -> None:
    assert objects_are_equal(
        stack_along_seq((torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([4, 5]))),
        torch.tensor([[0, 2, 4], [1, 3, 5]]),
    )


def test_repeat_along_seq_1d_raises() -> None:
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        repeat_along_seq(torch.ones(3), repeats=2)


########################################
#     Tests for repeat_along_batch     #
########################################


def test_repeat_along_batch_repeats_2() -> None:
    assert objects_are_equal(
        repeat_along_batch(torch.tensor([[0, 1], [2, 3]]), 2),
        torch.tensor([[0, 1], [2, 3], [0, 1], [2, 3]]),
    )


def test_repeat_along_batch_repeats_1() -> None:
    assert objects_are_equal(
        repeat_along_batch(torch.tensor([[0, 1], [2, 3]]), 1), torch.tensor([[0, 1], [2, 3]])
    )


def test_repeat_along_batch_repeats_0() -> None:
    assert objects_are_equal(
        repeat_along_batch(torch.tensor([[0, 1], [2, 3]]), 0), torch.zeros(0, 2, dtype=torch.long)
    )


def test_repeat_along_batch_1d() -> None:
    assert objects_are_equal(
        repeat_along_batch(torch.tensor([1, 2]), 2), torch.tensor([1, 2, 1, 2])
    )


def test_repeat_along_batch_3d_shape() -> None:
    assert repeat_along_batch(torch.zeros(2, 3, 4), 3).shape == (6, 3, 4)


def test_repeat_along_batch_dtype_preserved() -> None:
    assert repeat_along_batch(torch.ones(2, 2, dtype=torch.float64), 2).dtype == torch.float64


def test_repeat_along_batch_returns_copy() -> None:
    tensor = torch.ones(2, 2)
    assert repeat_along_batch(tensor, 1) is not tensor


def test_repeat_along_batch_scalar() -> None:
    with pytest.raises(ValueError, match=r"requires a tensor with at least 1 dimensions"):
        repeat_along_batch(torch.tensor(1.0), 2)


def test_repeat_along_batch_negative_repeats() -> None:
    with pytest.raises(RuntimeError, match="negative"):
        repeat_along_batch(torch.ones(2, 2), -1)


#####################################
#     Tests for the edge cases      #
#####################################


@pytest.mark.parametrize("func", [cat_along_batch, cat_along_seq])
def test_cat_empty_list_raises(func: Callable[[list[torch.Tensor]], torch.Tensor]) -> None:
    with pytest.raises(ValueError, match=r"expected a non-empty list of Tensors"):
        func([])


@pytest.mark.parametrize("func", [cat_along_batch, cat_along_seq])
def test_cat_single_tensor_keeps_values(func: Callable[[list[torch.Tensor]], torch.Tensor]) -> None:
    assert objects_are_equal(func([torch.tensor([[1, 2], [3, 4]])]), torch.tensor([[1, 2], [3, 4]]))


def test_cat_along_batch_mismatched_seq_size_raises() -> None:
    with pytest.raises(RuntimeError, match=r"Sizes of tensors must match except in dimension 0"):
        cat_along_batch([torch.ones(2, 2), torch.ones(2, 3)])


def test_cat_along_seq_mismatched_batch_size_raises() -> None:
    with pytest.raises(RuntimeError, match=r"Sizes of tensors must match except in dimension 1"):
        cat_along_seq([torch.ones(2, 2), torch.ones(3, 2)])


def test_cat_along_batch_different_seq_sizes_is_allowed_only_along_batch() -> None:
    assert objects_are_equal(
        cat_along_batch([torch.ones(1, 2), torch.zeros(2, 2)]),
        torch.tensor([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]),
    )


def test_cat_along_seq_different_seq_sizes() -> None:
    assert objects_are_equal(
        cat_along_seq([torch.ones(2, 1), torch.zeros(2, 2)]),
        torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    )


def test_cat_along_batch_empty_batch_tensor() -> None:
    assert objects_are_equal(
        cat_along_batch([torch.zeros(0, 2), torch.ones(1, 2)]), torch.ones(1, 2)
    )


@pytest.mark.parametrize("func", [stack_along_batch, stack_along_seq])
def test_stack_empty_list_raises(func: Callable[[list[torch.Tensor]], torch.Tensor]) -> None:
    with pytest.raises(RuntimeError, match=r"stack expects a non-empty TensorList"):
        func([])


@pytest.mark.parametrize("func", [stack_along_batch, stack_along_seq])
def test_stack_mismatched_shapes_raises(
    func: Callable[[list[torch.Tensor]], torch.Tensor],
) -> None:
    with pytest.raises(RuntimeError, match=r"stack expects each tensor to be equal size"):
        func([torch.ones(2, 2), torch.ones(3, 2)])


def test_stack_along_batch_single_tensor_shape() -> None:
    assert stack_along_batch([torch.ones(2, 2)]).shape == (1, 2, 2)


def test_stack_along_seq_single_tensor_shape() -> None:
    assert stack_along_seq([torch.ones(2, 2)]).shape == (2, 1, 2)


def test_stack_along_batch_values() -> None:
    assert objects_are_equal(
        stack_along_batch([torch.tensor([1, 2]), torch.tensor([3, 4])]),
        torch.tensor([[1, 2], [3, 4]]),
    )


def test_stack_along_seq_values() -> None:
    assert objects_are_equal(
        stack_along_seq([torch.tensor([1, 2]), torch.tensor([3, 4])]),
        torch.tensor([[1, 3], [2, 4]]),
    )


@pytest.mark.parametrize("func", [cat_along_batch, cat_along_seq])
def test_cat_does_not_modify_inputs(func: Callable[[list[torch.Tensor]], torch.Tensor]) -> None:
    tensors = [torch.ones(2, 2), torch.zeros(2, 2)]
    func(tensors)
    assert objects_are_equal(tensors, [torch.ones(2, 2), torch.zeros(2, 2)])

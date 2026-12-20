from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from batchtensor.tensor import (
    flip_along_batch,
    flip_along_seq,
    permute_along_batch,
    permute_along_seq,
    roll_along_batch,
    roll_along_seq,
    shuffle_along_batch,
    shuffle_along_seq,
)

INDEX_DTYPES = [torch.int, torch.long]

#########################################
#     Tests for permute_along_batch     #
#########################################


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_permute_along_batch(dtype: torch.dtype) -> None:
    assert objects_are_equal(
        permute_along_batch(
            torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
            torch.tensor([4, 3, 2, 1, 0], dtype=dtype),
        ),
        torch.tensor([[8, 9], [6, 7], [4, 5], [2, 3], [0, 1]]),
    )


def test_permute_along_batch_incorrect_shape() -> None:
    with pytest.raises(
        ValueError,
        match=r"permutation shape \(.*\) is not compatible with tensor shape \(.*\)",
    ):
        permute_along_batch(
            torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
            torch.tensor([4, 3, 2, 1, 0, 2, 0]),
        )


#######################################
#     Tests for permute_along_seq     #
#######################################


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_permute_along_seq(dtype: torch.dtype) -> None:
    assert objects_are_equal(
        permute_along_seq(
            torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
            torch.tensor([4, 3, 2, 1, 0], dtype=dtype),
        ),
        torch.tensor([[4, 3, 2, 1, 0], [9, 8, 7, 6, 5]]),
    )


def test_permute_along_seq_incorrect_shape() -> None:
    with pytest.raises(
        ValueError,
        match=r"permutation shape \(.*\) is not compatible with tensor shape \(.*\)",
    ):
        permute_along_seq(
            torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]), torch.tensor([4, 3, 2, 1, 0, 2, 0])
        )


#########################################
#     Tests for shuffle_along_batch     #
#########################################


@patch(
    "batchtensor.utils.seed.torch.randperm",
    lambda *args, **kwargs: torch.tensor([2, 1, 3, 0]),  # noqa: ARG005
)
def test_shuffle_along_batch() -> None:
    assert objects_are_equal(
        shuffle_along_batch(torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])),
        torch.tensor([[6, 7, 8], [3, 4, 5], [9, 10, 11], [0, 1, 2]]),
    )


def test_shuffle_along_batch_same_random_seed() -> None:
    tensor = torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])
    assert objects_are_equal(
        shuffle_along_batch(tensor, generator=make_torch_generator(1)),
        shuffle_along_batch(tensor, generator=make_torch_generator(1)),
    )


def test_shuffle_along_batch_different_random_seeds() -> None:
    tensor = torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])
    assert not objects_are_equal(
        shuffle_along_batch(tensor, generator=make_torch_generator(1)),
        shuffle_along_batch(tensor, generator=make_torch_generator(2)),
    )


def test_shuffle_along_batch_multiple_shuffle() -> None:
    tensor = torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])
    generator = make_torch_generator(1)
    assert not objects_are_equal(
        shuffle_along_batch(tensor, generator=generator),
        shuffle_along_batch(tensor, generator=generator),
    )


#######################################
#     Tests for shuffle_along_seq     #
#######################################


@patch(
    "batchtensor.utils.seed.torch.randperm",
    lambda *args, **kwargs: torch.tensor([2, 4, 1, 3, 0]),  # noqa: ARG005
)
def test_shuffle_along_seq() -> None:
    assert objects_are_equal(
        shuffle_along_seq(torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])),
        torch.tensor([[2, 4, 1, 3, 0], [7, 9, 6, 8, 5]]),
    )


def test_shuffle_along_seq_same_random_seed() -> None:
    tensor = torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])
    assert objects_are_equal(
        shuffle_along_seq(tensor, generator=make_torch_generator(1)),
        shuffle_along_seq(tensor, generator=make_torch_generator(1)),
    )


def test_shuffle_along_seq_different_random_seeds() -> None:
    tensor = torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])
    assert not objects_are_equal(
        shuffle_along_seq(tensor, generator=make_torch_generator(1)),
        shuffle_along_seq(tensor, generator=make_torch_generator(2)),
    )


def test_shuffle_along_seq_multiple_shuffle() -> None:
    tensor = torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])
    generator = make_torch_generator(1)
    assert not objects_are_equal(
        shuffle_along_seq(tensor, generator=generator),
        shuffle_along_seq(tensor, generator=generator),
    )


def test_permute_along_batch_other_device_permutation() -> None:
    # The permutation is moved to the tensor device (here the "meta" device).
    out = permute_along_batch(torch.ones(3, 2, device="meta"), torch.tensor([2, 0, 1]))
    assert out.shape == (3, 2)


def test_shuffle_along_batch_int_seed_same_as_generator() -> None:
    tensor = torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])
    assert objects_are_equal(
        shuffle_along_batch(tensor, generator=7),
        shuffle_along_batch(tensor, generator=make_torch_generator(7)),
    )


def test_shuffle_along_batch_int_seed_repeat_call() -> None:
    tensor = torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])
    assert objects_are_equal(
        shuffle_along_batch(tensor, generator=7), shuffle_along_batch(tensor, generator=7)
    )


def test_shuffle_along_seq_int_seed_same_as_generator() -> None:
    tensor = torch.arange(12).reshape(2, 6)
    assert objects_are_equal(
        shuffle_along_seq(tensor, generator=7),
        shuffle_along_seq(tensor, generator=make_torch_generator(7)),
    )


def test_shuffle_along_seq_int_seed_repeat_call() -> None:
    tensor = torch.arange(12).reshape(2, 6)
    assert objects_are_equal(
        shuffle_along_seq(tensor, generator=7), shuffle_along_seq(tensor, generator=7)
    )


def test_permute_along_batch_permutation_2d() -> None:
    with pytest.raises(ValueError, match="permutation"):
        permute_along_batch(torch.ones(3, 2), torch.tensor([[0, 1, 2]]))


def test_permute_along_seq_permutation_2d() -> None:
    with pytest.raises(ValueError, match="permutation"):
        permute_along_seq(torch.ones(2, 3), torch.tensor([[0, 1, 2]]))


#########################################################
#     Tests for flip_along_batch and flip_along_seq     #
#########################################################


def test_flip_along_batch_default() -> None:
    assert objects_are_equal(
        flip_along_batch(torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]])),
        torch.tensor([[8, 7, 2, 1], [4, 9, 5, 6], [0, 1, 3, 2]]),
    )


def test_flip_along_batch_does_not_modify_input() -> None:
    tensor = torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]])
    flip_along_batch(tensor)
    assert objects_are_equal(tensor, torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]]))


def test_flip_along_seq_default() -> None:
    assert objects_are_equal(
        flip_along_seq(torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]])),
        torch.tensor([[2, 3, 1, 0], [6, 5, 9, 4], [1, 2, 7, 8]]),
    )


def test_flip_along_seq_does_not_modify_input() -> None:
    tensor = torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]])
    flip_along_seq(tensor)
    assert objects_are_equal(tensor, torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]]))


def test_flip_along_seq_1d_tensor() -> None:
    with pytest.raises(IndexError, match="Dimension out of range"):
        flip_along_seq(torch.tensor([0, 4, 8]))


#########################################################
#     Tests for roll_along_batch and roll_along_seq     #
#########################################################


def test_roll_along_batch_shifts_1() -> None:
    assert objects_are_equal(
        roll_along_batch(torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]]), 1),
        torch.tensor([[8, 7, 2, 1], [0, 1, 3, 2], [4, 9, 5, 6]]),
    )


def test_roll_along_batch_shifts_neg1() -> None:
    assert objects_are_equal(
        roll_along_batch(torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]]), -1),
        torch.tensor([[4, 9, 5, 6], [8, 7, 2, 1], [0, 1, 3, 2]]),
    )


def test_roll_along_batch_shifts_5() -> None:
    assert objects_are_equal(
        roll_along_batch(torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]]), 5),
        torch.tensor([[4, 9, 5, 6], [8, 7, 2, 1], [0, 1, 3, 2]]),
    )


def test_roll_along_batch_does_not_modify_input() -> None:
    tensor = torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]])
    roll_along_batch(tensor, 1)
    assert objects_are_equal(tensor, torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]]))


def test_roll_along_seq_shifts_1() -> None:
    assert objects_are_equal(
        roll_along_seq(torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]]), 1),
        torch.tensor([[2, 0, 1, 3], [6, 4, 9, 5], [1, 8, 7, 2]]),
    )


def test_roll_along_seq_shifts_neg1() -> None:
    assert objects_are_equal(
        roll_along_seq(torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]]), -1),
        torch.tensor([[1, 3, 2, 0], [9, 5, 6, 4], [7, 2, 1, 8]]),
    )


def test_roll_along_seq_shifts_5() -> None:
    assert objects_are_equal(
        roll_along_seq(torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]]), 5),
        torch.tensor([[2, 0, 1, 3], [6, 4, 9, 5], [1, 8, 7, 2]]),
    )


def test_roll_along_seq_does_not_modify_input() -> None:
    tensor = torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]])
    roll_along_seq(tensor, 1)
    assert objects_are_equal(tensor, torch.tensor([[0, 1, 3, 2], [4, 9, 5, 6], [8, 7, 2, 1]]))


def test_roll_along_seq_1d_tensor() -> None:
    with pytest.raises(IndexError, match="Dimension out of range"):
        roll_along_seq(torch.tensor([0, 4, 8]), 1)


def test_roll_along_batch_shifts_larger_than_batch_size() -> None:
    assert objects_are_equal(
        roll_along_batch(torch.tensor([[0, 1], [2, 3]]), 5), torch.tensor([[2, 3], [0, 1]])
    )


def test_roll_along_seq_shifts_larger_than_seq_len() -> None:
    assert objects_are_equal(
        roll_along_seq(torch.tensor([[0, 1, 2], [3, 4, 5]]), 4),
        torch.tensor([[2, 0, 1], [5, 3, 4]]),
    )


def test_roll_along_batch_shifts_0() -> None:
    assert objects_are_equal(
        roll_along_batch(torch.tensor([[0, 1], [2, 3]]), 0), torch.tensor([[0, 1], [2, 3]])
    )


#####################################
#     Tests for the edge cases      #
#####################################


def test_flip_along_batch_empty_batch() -> None:
    assert objects_are_equal(flip_along_batch(torch.zeros(0, 2)), torch.zeros(0, 2))


def test_flip_along_batch_single_item_is_unchanged() -> None:
    assert objects_are_equal(flip_along_batch(torch.tensor([[1, 2]])), torch.tensor([[1, 2]]))


def test_flip_along_batch_3d_only_flips_the_batch() -> None:
    assert objects_are_equal(
        flip_along_batch(torch.tensor([[[1, 2]], [[3, 4]]])), torch.tensor([[[3, 4]], [[1, 2]]])
    )


def test_flip_along_seq_3d_only_flips_the_seq() -> None:
    assert objects_are_equal(
        flip_along_seq(torch.tensor([[[1], [2], [3]]])), torch.tensor([[[3], [2], [1]]])
    )


def test_flip_along_batch_twice_is_identity() -> None:
    tensor = torch.arange(6).reshape(3, 2)
    assert objects_are_equal(flip_along_batch(flip_along_batch(tensor)), tensor)


def test_roll_along_batch_empty_batch() -> None:
    assert objects_are_equal(roll_along_batch(torch.zeros(0, 2), shifts=1), torch.zeros(0, 2))


def test_roll_along_batch_negative_shift_larger_than_batch_size() -> None:
    assert objects_are_equal(roll_along_batch(torch.arange(3), shifts=-4), torch.tensor([1, 2, 0]))


def test_roll_along_seq_empty_seq() -> None:
    assert objects_are_equal(roll_along_seq(torch.zeros(2, 0), shifts=1), torch.zeros(2, 0))


def test_roll_along_batch_inverse_shift_is_identity() -> None:
    tensor = torch.arange(6).reshape(3, 2)
    assert objects_are_equal(
        roll_along_batch(roll_along_batch(tensor, shifts=2), shifts=-2), tensor
    )


def test_shuffle_along_batch_single_item_is_unchanged() -> None:
    assert objects_are_equal(shuffle_along_batch(torch.tensor([[1, 2]])), torch.tensor([[1, 2]]))


def test_shuffle_along_batch_keeps_the_rows() -> None:
    tensor = torch.arange(10).reshape(5, 2)
    out = shuffle_along_batch(tensor, generator=make_torch_generator(0))
    assert objects_are_equal(out.sort(dim=0).values, tensor)


def test_shuffle_along_batch_moves_rows_together() -> None:
    tensor = torch.arange(10).reshape(5, 2)
    out = shuffle_along_batch(tensor, generator=make_torch_generator(0))
    assert objects_are_equal(out[:, 1] - out[:, 0], torch.ones(5, dtype=torch.long))


def test_shuffle_along_batch_does_not_modify_input() -> None:
    tensor = torch.arange(10).reshape(5, 2)
    shuffle_along_batch(tensor, generator=make_torch_generator(0))
    assert objects_are_equal(tensor, torch.arange(10).reshape(5, 2))


def test_shuffle_along_seq_keeps_the_batch_rows_independent_of_the_values() -> None:
    tensor = torch.arange(10).reshape(2, 5)
    out = shuffle_along_seq(tensor, generator=make_torch_generator(0))
    assert objects_are_equal(out.sort(dim=1).values, tensor)

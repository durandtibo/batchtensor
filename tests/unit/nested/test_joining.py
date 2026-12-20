from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any, cast

import pytest
import torch
from coola.equality import objects_are_equal

from batchtensor.nested import (
    cat_along_batch,
    cat_along_seq,
    repeat_along_batch,
    repeat_along_seq,
    stack_along_batch,
    stack_along_seq,
)

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence

    from batchtensor.nested import NestedTensor

#####################################
#     Tests for cat_along_batch     #
#####################################


@pytest.mark.parametrize(
    "data",
    [
        [
            {"a": torch.tensor([[0, 1, 2], [4, 5, 6]]), "b": torch.tensor([[7], [8]])},
            {"a": torch.tensor([[10, 11, 12], [14, 15, 16]]), "b": torch.tensor([[17], [18]])},
        ],
        (
            {"a": torch.tensor([[0, 1, 2], [4, 5, 6]]), "b": torch.tensor([[7], [8]])},
            {"a": torch.tensor([[10, 11, 12], [14, 15, 16]]), "b": torch.tensor([[17], [18]])},
        ),
        [
            {"a": torch.tensor([[0, 1, 2], [4, 5, 6]]), "b": torch.tensor([[7], [8]])},
            {"a": torch.tensor([[10, 11, 12]]), "b": torch.tensor([[17]])},
            {"a": torch.tensor([[14, 15, 16]]), "b": torch.tensor([[18]])},
        ],
    ],
)
def test_cat_along_batch(data: Sequence[dict[Hashable, torch.Tensor]]) -> None:
    assert objects_are_equal(
        cat_along_batch(data),
        {
            "a": torch.tensor([[0, 1, 2], [4, 5, 6], [10, 11, 12], [14, 15, 16]]),
            "b": torch.tensor([[7], [8], [17], [18]]),
        },
    )


def test_cat_along_batch_empty() -> None:
    with pytest.raises(ValueError, match="items must contain at least one structure"):
        cat_along_batch([])


def test_cat_along_batch_key_mismatch() -> None:
    with pytest.raises(ValueError, match="same keys"):
        cat_along_batch(
            [
                {"a": torch.tensor([[0, 1], [2, 3]])},
                {"b": torch.tensor([[4, 5]])},
            ]
        )


###################################
#     Tests for cat_along_seq     #
###################################


@pytest.mark.parametrize(
    "data",
    [
        [
            {"a": torch.tensor([[0, 1, 2], [4, 5, 6]]), "b": torch.tensor([[7], [8]])},
            {
                "a": torch.tensor([[10, 11, 12], [13, 14, 15]]),
                "b": torch.tensor([[17, 18], [18, 19]]),
            },
        ],
        (
            {"a": torch.tensor([[0, 1, 2], [4, 5, 6]]), "b": torch.tensor([[7], [8]])},
            {
                "a": torch.tensor([[10, 11, 12], [13, 14, 15]]),
                "b": torch.tensor([[17, 18], [18, 19]]),
            },
        ),
        [
            {"a": torch.tensor([[0, 1, 2], [4, 5, 6]]), "b": torch.tensor([[7], [8]])},
            {"a": torch.tensor([[10, 11], [13, 14]]), "b": torch.tensor([[17], [18]])},
            {"a": torch.tensor([[12], [15]]), "b": torch.tensor([[18], [19]])},
        ],
    ],
)
def test_cat_along_seq(data: Sequence[dict[Hashable, torch.Tensor]]) -> None:
    assert objects_are_equal(
        cat_along_seq(data),
        {
            "a": torch.tensor([[0, 1, 2, 10, 11, 12], [4, 5, 6, 13, 14, 15]]),
            "b": torch.tensor([[7, 17, 18], [8, 18, 19]]),
        },
    )


def test_cat_along_seq_empty() -> None:
    with pytest.raises(ValueError, match="items must contain at least one structure"):
        cat_along_seq([])


def test_cat_along_seq_key_mismatch() -> None:
    with pytest.raises(ValueError, match="same keys"):
        cat_along_seq(
            [
                {"a": torch.tensor([[0, 1], [2, 3]])},
                {"b": torch.tensor([[4, 5]])},
            ]
        )


######################################
#     Tests for repeat_along_seq     #
######################################


def test_repeat_along_seq_tensor_repeats_0() -> None:
    assert objects_are_equal(
        repeat_along_seq(
            torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0, 9.0]]), repeats=0
        ),
        torch.zeros(2, 0),
    )


def test_repeat_along_seq_tensor_repeats_1() -> None:
    assert objects_are_equal(
        repeat_along_seq(torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]), repeats=1),
        torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
    )


def test_repeat_along_seq_tensor_repeats_2() -> None:
    assert objects_are_equal(
        repeat_along_seq(torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]), repeats=2),
        torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4], [5, 6, 7, 8, 9, 5, 6, 7, 8, 9]]),
    )


def test_repeat_along_seq_tensor_repeats_3d() -> None:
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


def test_repeat_along_seq_dict_repeats_0() -> None:
    assert objects_are_equal(
        repeat_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            },
            repeats=0,
        ),
        {"a": torch.zeros(2, 0, dtype=torch.long), "b": torch.zeros(1, 0, dtype=torch.long)},
    )


def test_repeat_along_seq_dict_repeats_1() -> None:
    assert objects_are_equal(
        repeat_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            },
            repeats=1,
        ),
        {
            "a": torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
            "b": torch.tensor([[4, 3, 2, 1, 0]]),
        },
    )


def test_repeat_along_seq_dict_repeats_2() -> None:
    assert objects_are_equal(
        repeat_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            },
            repeats=2,
        ),
        {
            "a": torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4], [5, 6, 7, 8, 9, 5, 6, 7, 8, 9]]),
            "b": torch.tensor([[4, 3, 2, 1, 0, 4, 3, 2, 1, 0]]),
        },
    )


def test_repeat_along_seq_dict_repeats_3d() -> None:
    assert objects_are_equal(
        repeat_along_seq(
            {
                "a": torch.tensor(
                    [
                        [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],
                        [[10, 11], [12, 13], [14, 15], [16, 17], [18, 19]],
                    ]
                ),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
            },
            repeats=2,
        ),
        {
            "a": torch.tensor(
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
            "b": torch.tensor([[4, 3, 2, 1, 0, 4, 3, 2, 1, 0]]),
        },
    )


def test_repeat_along_seq_dict_nested() -> None:
    assert objects_are_equal(
        repeat_along_seq(
            {
                "a": torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
                "b": torch.tensor([[4, 3, 2, 1, 0]]),
                "list": [torch.tensor([[5, 6, 7, 8, 9]])],
            },
            repeats=2,
        ),
        {
            "a": torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4], [5, 6, 7, 8, 9, 5, 6, 7, 8, 9]]),
            "b": torch.tensor([[4, 3, 2, 1, 0, 4, 3, 2, 1, 0]]),
            "list": [torch.tensor([[5, 6, 7, 8, 9, 5, 6, 7, 8, 9]])],
        },
    )


#######################################
#     Tests for stack_along_batch     #
#######################################


def test_stack_along_batch() -> None:
    assert objects_are_equal(
        stack_along_batch(
            [
                {"a": torch.tensor([0, 1, 2]), "b": torch.tensor(1)},
                {"a": torch.tensor([3, 4, 5]), "b": torch.tensor(2)},
            ]
        ),
        {"a": torch.tensor([[0, 1, 2], [3, 4, 5]]), "b": torch.tensor([1, 2])},
    )


def test_stack_along_batch_empty() -> None:
    with pytest.raises(ValueError, match="items must contain at least one structure"):
        stack_along_batch([])


def test_stack_along_batch_key_mismatch() -> None:
    with pytest.raises(ValueError, match="same keys"):
        stack_along_batch(
            [
                {"a": torch.tensor([0, 1])},
                {"b": torch.tensor([2, 3])},
            ]
        )


#####################################
#     Tests for stack_along_seq     #
#####################################


def test_stack_along_seq() -> None:
    assert objects_are_equal(
        stack_along_seq(
            [
                {"a": torch.tensor([0, 1]), "b": torch.tensor([10, 11])},
                {"a": torch.tensor([2, 3]), "b": torch.tensor([12, 13])},
            ]
        ),
        {"a": torch.tensor([[0, 2], [1, 3]]), "b": torch.tensor([[10, 12], [11, 13]])},
    )


def test_stack_along_seq_empty() -> None:
    with pytest.raises(ValueError, match="items must contain at least one structure"):
        stack_along_seq([])


def test_stack_along_seq_key_mismatch() -> None:
    with pytest.raises(ValueError, match="same keys"):
        stack_along_seq(
            [
                {"a": torch.tensor([0, 1])},
                {"b": torch.tensor([2, 3])},
            ]
        )


def test_cat_along_batch_nested() -> None:
    data: list[NestedTensor] = [
        {"a": torch.ones(1, 2), "b": [torch.zeros(1), (torch.ones(1, 3),)]},
        {"a": torch.ones(2, 2), "b": [torch.zeros(2), (torch.ones(2, 3),)]},
    ]
    out = cast("Any", cat_along_batch(data))
    assert out["a"].shape == (3, 2)
    assert out["b"][0].shape == (3,)
    assert isinstance(out["b"], list)
    assert isinstance(out["b"][1], tuple)
    assert out["b"][1][0].shape == (3, 3)


def test_stack_along_seq_list() -> None:
    data: list[NestedTensor] = [[torch.ones(2, 3)], [torch.ones(2, 3)]]
    out = cast("Any", stack_along_seq(data))
    assert out[0].shape == (2, 2, 3)


def test_cat_along_batch_length_mismatch() -> None:
    data: list[NestedTensor] = [[torch.ones(1)], [torch.ones(1), torch.ones(1)]]
    with pytest.raises(ValueError, match="same length"):
        cat_along_batch(data)


def test_cat_along_batch_defaultdict() -> None:
    d = defaultdict(torch.Tensor, {"a": torch.ones(1)})
    assert cast("Any", cat_along_batch([d, d]))["a"].shape == (2,)


########################################
#     Tests for repeat_along_batch     #
########################################


def test_repeat_along_batch_tensor() -> None:
    assert objects_are_equal(
        repeat_along_batch(torch.tensor([1, 2]), 2), torch.tensor([1, 2, 1, 2])
    )


def test_repeat_along_batch_dict() -> None:
    assert objects_are_equal(
        repeat_along_batch({"a": torch.tensor([[0, 1], [2, 3]]), "b": torch.tensor([4, 5])}, 2),
        {
            "a": torch.tensor([[0, 1], [2, 3], [0, 1], [2, 3]]),
            "b": torch.tensor([4, 5, 4, 5]),
        },
    )


def test_repeat_along_batch_list() -> None:
    assert objects_are_equal(
        repeat_along_batch([torch.tensor([1]), torch.tensor([2])], 2),
        [torch.tensor([1, 1]), torch.tensor([2, 2])],
    )


def test_repeat_along_batch_non_tensor_leaf() -> None:
    data: Any = {"a": "x"}
    with pytest.raises(TypeError, match=r"Expected a torch.Tensor leaf but received str"):
        repeat_along_batch(data, 2)


#####################################
#     Tests for the edge cases      #
#####################################


def test_cat_along_batch_mismatched_shapes_raises() -> None:
    with pytest.raises(RuntimeError, match=r"Sizes of tensors must match except in dimension 0"):
        cat_along_batch([{"a": torch.ones(2, 2)}, {"a": torch.ones(2, 3)}])


def test_cat_along_batch_non_tensor_leaf_raises() -> None:
    data: Any = [{"a": torch.ones(2, 2)}, {"a": 1}]
    with pytest.raises(TypeError, match=r"Expected a torch.Tensor leaf but received int"):
        cat_along_batch(data)


def test_cat_along_seq_non_tensor_leaf_raises() -> None:
    data: Any = [{"a": torch.ones(2, 2)}, {"a": 1}]
    with pytest.raises(TypeError, match=r"Expected a torch.Tensor leaf but received int"):
        cat_along_seq(data)


def test_cat_along_batch_single_item() -> None:
    assert objects_are_equal(
        cat_along_batch([{"a": torch.tensor([[1, 2]])}]), {"a": torch.tensor([[1, 2]])}
    )


def test_cat_along_batch_does_not_modify_inputs() -> None:
    data = [{"a": torch.ones(1, 2)}, {"a": torch.zeros(1, 2)}]
    cat_along_batch(data)
    assert objects_are_equal(data, [{"a": torch.ones(1, 2)}, {"a": torch.zeros(1, 2)}])


def test_stack_along_batch_mismatched_shapes_raises() -> None:
    with pytest.raises(RuntimeError, match=r"stack expects each tensor to be equal size"):
        stack_along_batch([{"a": torch.ones(2)}, {"a": torch.ones(3)}])


def test_stack_along_seq_non_tensor_leaf_raises() -> None:
    data: Any = [{"a": torch.ones(2)}, {"a": 1}]
    with pytest.raises(TypeError, match=r"Expected a torch.Tensor leaf but received int"):
        stack_along_seq(data)


def test_repeat_along_seq_non_tensor_leaf_raises() -> None:
    data: Any = {"a": 1}
    with pytest.raises(TypeError, match=r"Expected a torch.Tensor leaf but received int"):
        repeat_along_seq(data, repeats=2)


def test_repeat_along_seq_1d_leaf_raises() -> None:
    with pytest.raises(ValueError, match=r"repeat_along_seq requires a tensor with at least 2"):
        repeat_along_seq({"a": torch.ones(2)}, repeats=2)


def test_repeat_along_batch_negative_repeats_raises() -> None:
    with pytest.raises(RuntimeError, match=r"negative dimension"):
        repeat_along_batch({"a": torch.ones(2, 1)}, repeats=-1)

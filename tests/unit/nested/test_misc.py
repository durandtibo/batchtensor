from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_equal
from coola.utils.tensor import get_available_devices

from batchtensor.nested import clone, contiguous, detach, pin_memory, to

if TYPE_CHECKING:
    from collections.abc import Callable

###########################
#     Tests for clone     #
###########################


def test_clone_tensor() -> None:
    tensor = torch.tensor([[0, 1], [2, 3]])
    out = clone(tensor)
    assert objects_are_equal(out, tensor)
    assert out is not tensor
    out[0, 0] = 999
    assert tensor[0, 0].item() == 0


def test_clone_dict() -> None:
    data = {"a": torch.tensor([[0, 1], [2, 3]]), "b": torch.tensor([4, 5])}
    out = cast("Any", clone(data))
    assert objects_are_equal(out, data)
    assert out["a"] is not data["a"]


################################
#     Tests for contiguous     #
################################


def test_contiguous_tensor() -> None:
    tensor = torch.tensor([[0, 1], [2, 3]]).t()
    out = contiguous(tensor)
    assert objects_are_equal(out, tensor)
    assert out.is_contiguous()


def test_contiguous_memory_format() -> None:
    out = contiguous(torch.zeros(2, 3, 4, 5), memory_format=torch.channels_last)
    assert out.is_contiguous(memory_format=torch.channels_last)


def test_contiguous_dict() -> None:
    data = {"a": torch.tensor([[0, 1], [2, 3]]), "b": torch.tensor([4, 5])}
    out = contiguous(data)
    assert objects_are_equal(out, data)


############################
#     Tests for detach     #
############################


def test_detach_tensor() -> None:
    tensor = torch.tensor([[0.0, 1.0], [2.0, 3.0]], requires_grad=True)
    out = detach(tensor)
    assert out.requires_grad is False
    assert objects_are_equal(out, tensor.detach())


def test_detach_dict() -> None:
    data = {
        "a": torch.tensor([[0.0, 1.0], [2.0, 3.0]], requires_grad=True),
        "b": torch.tensor([4.0, 5.0]),
    }
    out = cast("Any", detach(data))
    assert out["a"].requires_grad is False


################################
#     Tests for pin_memory     #
################################


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pin_memory requires CUDA")
def test_pin_memory_tensor() -> None:
    tensor = torch.tensor([[0, 1], [2, 3]])
    out = pin_memory(tensor)
    assert objects_are_equal(out, tensor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pin_memory requires CUDA")
def test_pin_memory_dict() -> None:
    data = {"a": torch.tensor([[0, 1], [2, 3]]), "b": torch.tensor([4, 5])}
    out = pin_memory(data)
    assert objects_are_equal(out, data)


@patch("torch.Tensor.pin_memory", lambda self: self)
def test_pin_memory_dict_mocked() -> None:
    # Mocks ``torch.Tensor.pin_memory`` so the recursion logic is exercised
    # even on machines without CUDA (pinning is otherwise a CUDA-only op).
    data = {"a": torch.tensor([[0, 1], [2, 3]]), "b": torch.tensor([4, 5])}
    out = pin_memory(data)
    assert objects_are_equal(out, data)


########################
#     Tests for to     #
########################


def test_to_dtype_tensor() -> None:
    assert objects_are_equal(
        to(torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]), dtype=torch.float),
        torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0], [8.0, 9.0]]),
    )


def test_to_dtype_dict() -> None:
    assert objects_are_equal(
        to(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([4, 3, 2, 1, 0]),
            },
            dtype=torch.float,
        ),
        {
            "a": torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0], [8.0, 9.0]]),
            "b": torch.tensor([4, 3, 2, 1, 0], dtype=torch.float),
        },
    )


@pytest.mark.parametrize("device", get_available_devices())
def test_to_device(device: str) -> None:
    torch_device = torch.device(device)
    assert objects_are_equal(
        to(
            {
                "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]),
                "b": torch.tensor([4, 3, 2, 1, 0]),
            },
            device=torch_device,
        ),
        {
            "a": torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]], device=torch_device),
            "b": torch.tensor([4, 3, 2, 1, 0], device=torch_device),
        },
    )


#####################################
#     Tests for the edge cases      #
#####################################


def test_clone_keeps_autograd_graph() -> None:
    tensor = torch.ones(2, 2, requires_grad=True)
    assert cast("Any", clone([tensor]))[0].requires_grad


def test_detach_removes_autograd_graph() -> None:
    tensor = torch.ones(2, 2, requires_grad=True)
    assert not cast("Any", detach({"a": tensor}))["a"].requires_grad


def test_detach_does_not_modify_input() -> None:
    tensor = torch.ones(2, 2, requires_grad=True)
    detach({"a": tensor})
    assert tensor.requires_grad


@pytest.mark.parametrize("func", [clone, contiguous, detach])
def test_empty_dict(func: Callable[[Any], Any]) -> None:
    assert func({}) == {}


@pytest.mark.parametrize("func", [clone, contiguous, detach])
def test_non_tensor_leaf_raises(func: Callable[[Any], Any]) -> None:
    with pytest.raises(TypeError, match=r"Expected a torch.Tensor leaf but received str"):
        func({"a": "abc"})


def test_contiguous_makes_transposed_leaf_contiguous() -> None:
    out = cast("Any", contiguous({"a": torch.ones(2, 3).t()}))
    assert out["a"].is_contiguous()


def test_to_non_tensor_leaf_raises() -> None:
    data: Any = [torch.ones(1), 1]
    with pytest.raises(TypeError, match=r"Expected a torch.Tensor leaf but received int"):
        to(data, dtype=torch.double)


def test_to_nested_containers() -> None:
    assert objects_are_equal(
        to({"a": [torch.ones(2, 1)], "b": (torch.zeros(2),)}, dtype=torch.long),
        {"a": [torch.ones(2, 1, dtype=torch.long)], "b": (torch.zeros(2, dtype=torch.long),)},
    )

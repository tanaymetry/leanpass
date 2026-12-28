import numpy as np
import pytest

from leanpass import Tensor, optim


@pytest.mark.parametrize("optimizer_cls", [optim.SGD, optim.Adam])
def test_zero_grad_resets_only_existing_gradients(optimizer_cls):
    frozen = Tensor([2.0], requires_grad=False)
    trainable = Tensor([1.0, 3.0], requires_grad=True)
    trainable.sum().backward()

    optimizer_cls([frozen, trainable]).zero_grad()

    assert frozen.grad is None
    np.testing.assert_array_equal(trainable.grad, [0.0, 0.0])


@pytest.mark.parametrize("optimizer_cls", [optim.SGD, optim.Adam])
def test_weight_decay_skips_frozen_parameter_after_zero_grad(optimizer_cls):
    frozen = Tensor([2.0], requires_grad=False)
    trainable = Tensor([1.0], requires_grad=True)
    optimizer = optimizer_cls([frozen, trainable], lr=0.1, weight_decay=0.5)

    optimizer.zero_grad()
    (frozen * trainable).sum().backward()
    optimizer.step()

    np.testing.assert_array_equal(frozen.data, [2.0])
    assert trainable.data[0] < 1.0

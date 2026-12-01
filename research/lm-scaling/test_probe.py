"""Exact three-coordinate positive control for the softmax perturbation estimator."""

import itertools

import torch
from torch import nn
from torch.nn import functional as F

from probe import fisher


def test_enumerated_dropout_objective_and_gradient() -> None:
    torch.manual_seed(91)
    h = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    head = nn.Linear(3, 4, dtype=torch.float64)
    lp = head(h).log_softmax(-1)
    p = lp.exp()
    q = 0.2
    quadratic = torch.zeros_like(h[:, 0])
    kl = torch.zeros_like(quadratic)
    loss_change = torch.zeros_like(quadratic)
    for mask in itertools.product([0.0, 1.0], repeat=3):
        keep = h.new_tensor(mask)
        prob = (1 - q) ** sum(mask) * q ** (3 - sum(mask))
        delta = F.linear(h * (keep / (1 - q) - 1), head.weight)
        perturbed = (head(h) + delta).log_softmax(-1)
        quadratic += (
            0.5 * prob * ((p * delta.square()).sum(-1) - (p * delta).sum(-1).square())
        )
        kl += prob * (p * (lp - perturbed)).sum(-1)
        loss_change += prob * (lp[:, 0] - perturbed[:, 0])
    torch.testing.assert_close(quadratic, fisher(h, head, q, lp))
    torch.testing.assert_close(kl, loss_change)
    args = (h, head.weight, head.bias)
    for left, right in zip(
        torch.autograd.grad(kl.sum(), args, retain_graph=True),
        torch.autograd.grad(loss_change.sum(), args),
        strict=True,
    ):
        torch.testing.assert_close(left, right)


def test_protecting_only_informative_coordinate_removes_gap() -> None:
    from probe import finite_gap

    h = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    head = nn.Linear(2, 3, bias=False, dtype=torch.float64)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1, 7], [3, 7], [-1, 7]], dtype=torch.float64))
    logp = head(h).log_softmax(-1)
    gap = finite_gap(
        h, head, 0.2, logp, 64, torch.Generator().manual_seed(17), protected=0
    )
    torch.testing.assert_close(gap, torch.zeros_like(gap), atol=1e-12, rtol=0)
    control = finite_gap(
        h, head, 0.2, logp, 64, torch.Generator().manual_seed(17), protected=1
    )
    assert control.item() > 0

import torch
from torch.nn import functional as F

from inverse_endpoint import base_penalty, endpoint_fit
from residual_endpoint import fit_plain
from residual_pilot import ResidualLM
from rnn import ByteLM


def test_score_is_residual_of_full_clean_gradient(monkeypatch) -> None:
    def forbid_masks(*args, **kwargs):
        raise AssertionError("Endpoint estimator requested dropout")

    monkeypatch.setattr(F, "dropout", forbid_masks)
    torch.manual_seed(12)
    model = ByteLM(5).double()
    data = torch.randint(256, (35, 7))
    fit = endpoint_fit(model, data)
    h = model(data[:, :-1])
    logits = model.head(h)
    loss = F.cross_entropy(logits.flatten(0, 1), data[:, 1:].flatten())
    clean = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True)
    objective = loss + fit["coefficient"] * base_penalty(model, h, logits)
    residual = torch.autograd.grad(objective, tuple(model.parameters()))
    g = torch.cat([x.flatten() for x in clean])
    r = torch.cat([x.flatten() for x in residual])
    assert abs(fit["clean_grad_norm"] - g.norm().item()) < 1e-9
    assert abs(fit["residual_norm"] - r.norm().item()) < 1e-9
    assert abs(fit["r2"] - (1 - r.dot(r) / g.dot(g)).item()) < 1e-9


def test_skip_fit_only_uses_ablated_model(monkeypatch) -> None:
    torch.manual_seed(7)
    model = ResidualLM(width=4, depth=2).double()
    forward = model.forward

    def ablated(tokens, skip, measure_identity=False):
        assert not skip
        return forward(tokens, skip, measure_identity)

    monkeypatch.setattr(model, "forward", ablated)
    batches = torch.randint(256, (3, 2, 6))
    fit = fit_plain(model, batches)
    ids = batches.flatten(0, 1)
    logits, penalty = model(ids[:, :-1], False, True)
    loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
    params = tuple(model.parameters())
    clean = torch.autograd.grad(loss, params, retain_graph=True)
    residual = torch.autograd.grad(loss + fit["coefficient"] * penalty.mean(), params)
    squared = sum(g.square().sum().item() for g in clean)
    error = sum(g.square().sum().item() for g in residual)
    assert abs(fit["gradient_norm"] - squared**0.5) < 1e-9
    assert abs(fit["residual_norm"] - error**0.5) < 1e-9
    assert abs(fit["r2"] - (1 - error / squared)) < 1e-9

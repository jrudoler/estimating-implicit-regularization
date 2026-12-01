import torch
from torch.nn import functional as F

from inverse_endpoint import base_penalty, endpoint_fit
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

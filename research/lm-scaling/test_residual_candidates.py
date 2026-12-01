import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from residual_candidates import candidate_objectives, fit_endpoint
from residual_endpoint import flat_gradient
from residual_pilot import ResidualLM


def test_penalty_derivatives_match_fixed_probe_finite_differences() -> None:
    torch.manual_seed(38)
    model = ResidualLM(width=5, depth=2).double()
    ids = torch.randint(256, (2, 6))
    initial = parameters_to_vector(model.parameters()).detach().clone()
    step = torch.randn_like(initial)
    step /= step.norm()
    loss, bases = candidate_objectives(model, ids, 9)
    logits, _ = model(ids[:, :-1], skip=False)
    torch.testing.assert_close(
        loss, F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
    )
    exact = torch.stack([step @ flat_gradient(b, model, retain=True) for b in bases])
    observations = []
    for sign in (-1, 1):
        vector_to_parameters(initial + sign * 1e-5 * step, model.parameters())
        observations.append(
            torch.stack(candidate_objectives(model, ids, 9)[1]).detach()
        )
    torch.testing.assert_close(
        (observations[1] - observations[0]) / 2e-5, exact, rtol=1e-4, atol=1e-8
    )


def test_joint_fit_matches_gradient_of_explicit_fitted_objective() -> None:
    torch.manual_seed(39)
    model = ResidualLM(width=4, depth=2).double()
    batches = torch.randint(256, (3, 2, 6))
    fit = fit_endpoint(model, batches)
    coefficients = torch.tensor(fit["joint"]["coefficients"], dtype=torch.float64)
    objectives = []
    for i, batch in enumerate(batches):
        loss, bases = candidate_objectives(model, batch, i)
        objectives.append(loss + coefficients @ torch.stack(bases))
    residual = flat_gradient(torch.stack(objectives).mean(), model)
    assert abs(fit["joint"]["residual_norm"] - residual.norm().item()) < 1e-10
    assert (
        fit["joint"]["r2"] >= max(v["r2"] for v in fit["individual"].values()) - 1e-10
    )

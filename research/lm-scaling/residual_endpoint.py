"""Estimate the identity penalty using only the ablated model at a trained endpoint."""

from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path

import torch
from torch import Tensor

from core.scalar_estimation import parameters64, scalar_projection
from inverse_report import pred_comparison
from probe import digest, examples, save, training_bytes
from residual_pilot import (
    ResidualLM,
    passage_tensors,
    token_loss,
    train_model,
    training_batches,
)


def flat_gradient(
    objective: Tensor, model: ResidualLM, *, retain: bool = False
) -> Tensor:
    params = tuple(model.parameters())
    gradients = torch.autograd.grad(
        objective, params, retain_graph=retain, allow_unused=True
    )
    return (
        torch.cat(
            [
                (g.detach() if g is not None else torch.zeros_like(p)).flatten()
                for p, g in zip(params, gradients, strict=True)
            ]
        )
        .cpu()
        .double()
    )


def fit_plain(model: ResidualLM, batches: Tensor) -> dict:
    weights = parameters64(model)
    g, a = torch.zeros_like(weights), torch.zeros_like(weights)
    n = batches[:, :, 1:].numel()
    for ids in batches:
        logits, penalty = model(ids[:, :-1], skip=False, measure_identity=True)
        assert penalty is not None
        g.add_(
            flat_gradient(token_loss(logits, ids, 0), model, retain=True), alpha=1 / n
        )
        a.add_(flat_gradient(penalty.sum(), model), alpha=1 / n)
    fit = scalar_projection(a, -g)
    ridge = scalar_projection(2 * weights, -g)
    head_indices = torch.cat(
        [
            torch.full((p.numel(),), name.startswith("readout."), dtype=torch.bool)
            for name, p in model.named_parameters()
        ]
    )
    return dict(
        coefficient=fit["scale_star_clamped"],
        signed=fit["scale_star"],
        r2=fit["projection_r2_clamped"],
        ridge_r2=ridge["projection_r2_clamped"],
        gradient_norm=g.norm().item(),
        residual_norm=fit["sse_clamped"] ** 0.5,
        head_fraction=(g[head_indices].square().sum() / g.square().sum()).item(),
    )


def skip_gradient_norm(model: ResidualLM, batches: Tensor) -> float:
    gradient = torch.zeros_like(parameters64(model))
    n = batches[:, :, 1:].numel()
    for ids in batches:
        logits, _ = model(ids[:, :-1], skip=True)
        gradient.add_(flat_gradient(token_loss(logits, ids, 0), model), alpha=1 / n)
    return gradient.norm().item()


def run(seed: int, output: Path, device: str) -> None:
    torch.manual_seed(seed)
    initial = ResidualLM().to(device)
    raw = training_bytes()
    batches = training_batches(raw, seed, 400, device)
    target, plain = copy.deepcopy(initial), copy.deepcopy(initial)
    train_model(target, batches, True)
    train_model(plain, batches, False)
    fits = {
        name: fit_plain(model, batches)
        for name, model in (("target", target), ("plain", plain))
    }
    coefficient = fits["target"]["coefficient"]
    if coefficient is None:
        raise ValueError("Cannot estimate a coefficient on a zero penalty gradient")
    replacement = plain
    if coefficient > 0:
        replacement = copy.deepcopy(initial)
        train_model(replacement, batches, False, coefficient)
    displacement = (parameters64(target) - parameters64(initial)).norm().item()
    train = [(ids, 0) for ids in batches]
    test = [passage_tensors(ex, device) for ex in examples("test")]
    comparisons = {}
    for arm, comparator in (("plain", plain), ("replacement", replacement)):
        distance = (parameters64(target) - parameters64(comparator)).norm().item()
        row = {"relative_weight_distance": distance / displacement}
        for split, sample in (("train", train), ("test", test)):
            row[split] = pred_comparison(
                lambda ids, offset: target(ids[:, :-1], True)[0][:, offset:],
                lambda ids, offset: comparator(ids[:, :-1], False)[0][:, offset:],
                sample,
            )
        comparisons[arm] = row
    result = dict(
        seed=seed,
        train_hash=digest(raw),
        targets=batches[:, :, 1:].numel(),
        skip_gradient_norm=skip_gradient_norm(target, batches),
        fits=fits,
        comparisons=comparisons,
    )
    save(output / f"{seed}.json", result)
    logging.info("seed=%s target fit=%s", seed, fits["target"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/generated/lm_scaling/residual/endpoint"),
    )
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    run(**vars(parser.parse_args()))

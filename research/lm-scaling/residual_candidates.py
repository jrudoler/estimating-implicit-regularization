"""Fit four candidate penalties on the full loss gradient after removing identity skips."""

from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path

import torch
from scipy.optimize import nnls
from torch import Tensor
from torch.nn import functional as F

from core.scalar_estimation import parameters64
from inverse_report import pred_comparison
from probe import digest, examples, save, training_bytes
from residual_endpoint import flat_gradient
from residual_pilot import ResidualLM, passage_tensors, train_model, training_batches

NAMES = ("response", "gain", "direction", "shallow")
ROOT = Path("data/generated/lm_scaling/residual/candidates")


def random_signs(x: Tensor, generator: torch.Generator) -> Tensor:
    return torch.empty_like(x).bernoulli_(0.5, generator=generator).mul_(2).sub_(1)


def candidate_objectives(
    model: ResidualLM, ids: Tensor, batch_index: int
) -> tuple[Tensor, tuple[Tensor, ...]]:
    """Evaluate fixed-probe, differentiable penalty values on the plain path."""
    return objectives(model, ids, batch_index, skip=False)


def objectives(
    model: ResidualLM, ids: Tensor, batch_index: int, *, skip: bool
) -> tuple[Tensor, tuple[Tensor, ...]]:
    rng = torch.Generator(device=ids.device).manual_seed(851003 + batch_index)
    labels = ids[:, 1:].flatten()
    embedding = model.embedding(ids[:, :-1])
    h = embedding
    response, gain, shallow = [], [], []
    for depth, block in enumerate(model.blocks, start=1):
        branch = block.transform(h)
        output = block.norm(h + branch if skip else branch)
        response.append(0.5 * branch.square().mean())
        v = random_signs(output, rng)
        (transported,) = torch.autograd.grad(output, h, v, create_graph=True)
        # Each vector has one random sign per hidden dimension and per position.
        ratio = transported.flatten(1).norm(dim=1) / v.flatten(1).norm(dim=1)
        gain.append(0.5 * (ratio - 1).square().mean())
        if depth < len(model.blocks):
            shallow.append(F.cross_entropy(model.readout(output).flatten(0, 1), labels))
        h = output
    logits = model.readout(h)
    perturbed = embedding + 0.05 * random_signs(embedding, rng)
    h = perturbed
    for block in model.blocks:
        branch = block.transform(h)
        h = block.norm(h + branch if skip else branch)
    v = random_signs(logits, rng)
    (first,) = torch.autograd.grad(logits, embedding, v, create_graph=True)
    (second,) = torch.autograd.grad(model.readout(h), perturbed, v, create_graph=True)
    direction = 1 - F.cosine_similarity(first.flatten(1), second.flatten(1)).mean()
    bases = (
        torch.stack(response).mean(),
        torch.stack(gain).mean(),
        direction,
        torch.stack(shallow).mean(),
    )
    return F.cross_entropy(logits.flatten(0, 1), labels), bases


def measure_properties(seed: int, output: Path, device: str) -> None:
    torch.manual_seed(seed)
    initial = ResidualLM().to(device)
    batches = training_batches(training_bytes(), seed, 400, device)
    test = [
        torch.tensor(list(excerpt.encode()[:97]), device=device).unsqueeze(0)
        for _, _, excerpt in examples("test")
    ]
    rows = []
    for skip in (False, True):
        model = copy.deepcopy(initial)
        for phase in ("initial", "trained"):
            if phase == "trained":
                train_model(model, batches, skip)
            for article, ids in enumerate(test):
                _, bases = objectives(model, ids, 50000 + article, skip=skip)
                rows.append(
                    dict(
                        skip=skip,
                        phase=phase,
                        article=article,
                        **{k: v.item() for k, v in zip(NAMES, bases, strict=True)},
                    )
                )
    save(output / "properties" / f"{seed}.json", dict(seed=seed, rows=rows))


def score(gradients: Tensor, coefficients: Tensor) -> dict:
    g, bases = gradients[0], gradients[1:]
    residual_norm = (g + coefficients @ bases).norm().item()
    return dict(
        coefficients=coefficients.tolist(),
        residual_norm=residual_norm,
        r2=1 - (residual_norm / g.norm().item()) ** 2,
    )


def solve(gradients: Tensor) -> Tensor:
    basis = gradients[1:].T.contiguous()
    scale = basis.norm(dim=0).clamp_min(1e-15)
    standardized, _ = nnls((basis / scale).numpy(), -gradients[0].numpy())
    return torch.from_numpy(standardized) / scale


def fit_endpoint(model: ResidualLM, batches: Tensor) -> dict:
    size = sum(p.numel() for p in model.parameters())
    halves = torch.zeros(2, 1 + len(NAMES), size, dtype=torch.float64)
    counts = torch.zeros(2, dtype=torch.float64)
    for index, ids in enumerate(batches):
        loss, bases = candidate_objectives(model, ids, index)
        n = ids[:, 1:].numel()
        counts[index % 2] += n
        for j, value in enumerate((loss, *bases)):
            halves[index % 2, j].add_(
                flat_gradient(value, model, retain=j < len(NAMES)), alpha=n
            )
    full = halves.sum(0) / counts.sum()
    even, odd = halves / counts[:, None, None]
    individual = {}
    for i, name in enumerate(NAMES, 1):
        single = full[[0, i]]
        individual[name] = score(single, solve(single))
    return dict(
        clean_norm=full[0].norm().item(),
        individual=individual,
        joint=score(full, solve(full)),
        split=score(odd, solve(even)),
    )


def retrain(
    initial: ResidualLM, batches: Tensor, coefficients: list[float]
) -> ResidualLM:
    model = copy.deepcopy(initial)
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    weights = model.embedding.weight.new_tensor(coefficients)
    for index, ids in enumerate(batches):
        loss, bases = candidate_objectives(model, ids, index)
        objective = loss + weights @ torch.stack(bases)
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
    return model


def run(seed: int, output: Path, device: str) -> None:
    torch.manual_seed(seed)
    initial = ResidualLM().to(device)
    raw = training_bytes()
    batches = training_batches(raw, seed, 400, device)
    target, plain = copy.deepcopy(initial), copy.deepcopy(initial)
    train_model(target, batches, True)
    train_model(plain, batches, False)
    fits = {}
    for name, model in (("target", target), ("plain", plain)):
        fits[name] = fit_endpoint(model, batches)
        logging.info("seed=%s endpoint=%s fits=%s", seed, name, fits[name])
    weights = fits["target"]["joint"]["coefficients"]
    replacement = retrain(initial, batches, weights) if any(weights) else plain
    comparisons = {}
    displacement = (parameters64(target) - parameters64(initial)).norm().item()
    test = [passage_tensors(ex, device) for ex in examples("test")]
    for name, model in (("plain", plain), ("replacement", replacement)):
        relative_distance = (
            parameters64(model) - parameters64(target)
        ).norm().item() / displacement
        row = dict(relative_weight_distance=relative_distance)
        for split, sample in (("train", [(ids, 0) for ids in batches]), ("test", test)):
            row[split] = pred_comparison(
                lambda ids, offset: target(ids[:, :-1], True)[0][:, offset:],
                lambda ids, offset: model(ids[:, :-1], False)[0][:, offset:],
                sample,
            )
        comparisons[name] = row
    save(
        output / f"{seed}.json",
        dict(
            seed=seed,
            train_hash=digest(raw),
            names=NAMES,
            fits=fits,
            comparisons=comparisons,
            targets=batches[:, :, 1:].numel(),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--properties", action="store_true")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = parser.parse_args()
    runner = measure_properties if args.properties else run
    runner(args.seed, args.output, args.device)

"""Train actual dropout targets, then estimate their penalty from clean endpoints."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from core.scalar_estimation import parameters64, scalar_projection
from probe import coordinate_curvature, digest, save, training_bytes
from rnn import ByteLM

ROOT = Path("data/generated/lm_scaling/inverse")
CHECKPOINTS = (800, 3200, 4000, 4800)
RATES = {"zero": 0.0, "low": 0.1, "high": 0.2, "explicit": 0.0}


def clean_dataset(device: str) -> Tensor:
    raw = torch.tensor(list(training_bytes()), dtype=torch.uint8)
    rng = torch.Generator().manual_seed(6941)
    starts = torch.randint(len(raw) - 32, (512,), generator=rng)
    return raw[starts[:, None] + torch.arange(33)].long().to(device)


def base_penalty(model: ByteLM, h: Tensor, logits: Tensor) -> Tensor:
    return (
        0.5 * coordinate_curvature(h, model.head, logits.log_softmax(-1)).sum(-1).mean()
    )


def endpoint_fit(model: ByteLM, data: Tensor) -> dict:
    """Only deterministic clean predictions, labels, weights and a unit-scale basis enter."""
    model.eval()
    params = tuple(model.parameters())
    weights = parameters64(model)
    g, a = torch.zeros_like(weights), torch.zeros_like(weights)
    loss_total = 0.0
    for batch in data.split(32):
        h = model(batch[:, :-1])
        logits = model.head(h)
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
        basis = base_penalty(model, h, logits)
        fraction = batch.numel() / data.numel()
        loss_total += loss.item() * fraction
        for value, acc in ((loss, g), (basis, a)):
            grad = torch.autograd.grad(value, params, retain_graph=acc is g)
            acc.add_(
                torch.cat([v.detach().reshape(-1) for v in grad]).cpu().double(),
                alpha=fraction,
            )
    ans = scalar_projection(a, -g)
    ridge = scalar_projection(2 * weights, -g)
    lam = ans["scale_star_clamped"]
    return dict(
        clean_loss=loss_total,
        signed=ans["scale_star"],
        coefficient=lam,
        equivalent_rate=lam / (1 + lam) if lam is not None else None,
        clean_grad_norm=ans["target_norm"],
        basis_grad_norm=ans["grad_p_norm"],
        residual_norm=ans["sse_clamped"] ** 0.5,
        r2=ans["projection_r2_clamped"],
        ridge_r2=ridge["projection_r2_clamped"],
    )


def load_model(path: Path, device: str) -> ByteLM:
    model = ByteLM(64).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


def train(
    directory: Path,
    seed: int,
    data: Tensor,
    rate: float,
    penalty: float,
    checkpoints: tuple[int, ...],
    verify_endpoint: Path | None = None,
) -> dict:
    """Training is allowed to know the intervention; no optimizer or mask state is saved."""
    directory.mkdir(parents=True, exist_ok=True)
    device = data.device
    torch.manual_seed(seed)
    model = ByteLM(64).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    rng = torch.Generator().manual_seed(27000 + seed)
    batches = torch.randint(len(data), (checkpoints[-1], 32), generator=rng).to(device)
    records = {}
    block_loss = 0.0
    for step, ids in enumerate(batches, 1):
        if step in (3201, 4001):
            for group in opt.param_groups:
                group["lr"] *= 0.1
        batch = data[ids]
        h = model(batch[:, :-1])
        logits = model.head(F.dropout(h, rate, training=True) if rate else h)
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
        if penalty:
            loss = loss + penalty * base_penalty(model, h, logits)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        block_loss += loss.detach().item()
        if step % 200 == 0:
            records[str(step)] = block_loss / 200
            block_loss = 0.0
        if verify_endpoint is not None and step == CHECKPOINTS[-1]:
            original = torch.load(
                verify_endpoint, map_location=device, weights_only=True
            )
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, original[name], atol=0, rtol=0)
        if step in checkpoints:
            torch.save(model.state_dict(), directory / f"{step}.pt")
    return records


def run(root: Path, seed: int, arm: str, device: str, extended: bool) -> None:
    data = clean_dataset(device)
    primary = root / f"{seed}-{arm}" / f"{CHECKPOINTS[-1]}.pt"
    checkpoints = (9600,) if extended else CHECKPOINTS
    if extended:
        root = root / "continuation"
    directory = root / f"{seed}-{arm}"
    objectives = train(
        directory,
        seed,
        data,
        RATES[arm],
        0.25 if arm == "explicit" else 0.0,
        checkpoints,
        primary if extended else None,
    )
    fits = {
        str(t): endpoint_fit(load_model(directory / f"{t}.pt", device), data)
        for t in checkpoints
    }
    result = dict(
        seed=seed,
        arm=arm,
        fits=fits,
        objective_200step_means=objectives,
        data_hash=digest(data.cpu().numpy().tobytes()),
        torch_version=str(torch.__version__),
        device=device,
    )
    if arm == "high":
        lam = fits[str(checkpoints[-1])]["coefficient"]
        if lam is None:
            raise ValueError("The penalty gradient has zero norm")
        train(root / f"{seed}-replacement", seed, data, 0.0, lam, checkpoints)
    save(directory / "result.json", result)
    logging.info("seed=%s arm=%s final=%s", seed, arm, fits[str(checkpoints[-1])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=RATES, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--extended", action="store_true")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    run(**vars(parser.parse_args()))

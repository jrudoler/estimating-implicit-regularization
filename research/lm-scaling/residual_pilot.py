"""Ablate identity skips and fit an identity-matching penalty in a causal byte LM."""

from __future__ import annotations

import argparse
import copy
import logging
import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from probe import REVISION, digest, examples, save, training_bytes

Passage = tuple[int, str, str]


class Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(width, width, kernel_size=3)
        self.out = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def transform(self, h: Tensor) -> Tensor:
        padded = F.pad(h.transpose(1, 2), (2, 0))
        return self.out(F.gelu(self.conv(padded).transpose(1, 2)))


class ResidualLM(nn.Module):
    def __init__(self, width: int = 64, depth: int = 4) -> None:
        super().__init__()
        self.embedding = nn.Embedding(256, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.readout = nn.Linear(width, 256)

    def forward(
        self, tokens: Tensor, skip: bool, measure_identity: bool = False
    ) -> tuple[Tensor, Tensor | None]:
        h = self.embedding(tokens)
        penalties = []
        for block in self.blocks:
            f = block.transform(h)
            if measure_identity:
                penalties.append(0.5 * (f - h).square().mean(-1))
            h = block.norm(h + f if skip else f)
        return self.readout(h), torch.stack(penalties).mean(0) if penalties else None


def passage_tensors(ex: Passage, device: str) -> tuple[Tensor, int]:
    _, prefix, text = ex
    ids = torch.tensor(list((prefix + text).encode()), device=device).unsqueeze(0)
    return ids, len(prefix.encode()) - 1


def token_loss(logits: Tensor, ids: Tensor, offset: int) -> Tensor:
    return F.cross_entropy(
        logits[:, offset:].flatten(0, 1),
        ids[:, offset + 1 :].flatten(),
        reduction="sum",
    )


@torch.no_grad()
def test_bpb(
    model: ResidualLM, skip: bool, sample: list[Passage], device: str
) -> float:
    loss = 0.0
    nbytes = 0
    for ex in sample:
        ids, offset = passage_tensors(ex, device)
        logits, _ = model(ids[:, :-1], skip)
        loss += token_loss(logits, ids, offset).item()
        nbytes += ids.size(1) - offset - 1
    return loss / (math.log(2) * nbytes)


def gradients(
    model: ResidualLM, sample: list[Passage], device: str
) -> tuple[Tensor, Tensor]:
    params = tuple(model.parameters())
    total = sum(len(text.encode()) for _, _, text in sample)
    differences, candidates = [], []
    for ex in sample:
        ids, offset = passage_tensors(ex, device)
        plain, penalty = model(ids[:, :-1], False, measure_identity=True)
        residual, _ = model(ids[:, :-1], True)
        delta = token_loss(residual, ids, offset) - token_loss(plain, ids, offset)
        assert penalty is not None
        for objective, pieces in (
            (delta, differences),
            (penalty[:, offset:].sum(), candidates),
        ):
            gs = torch.autograd.grad(
                objective, params, retain_graph=pieces is differences, allow_unused=True
            )
            pieces.append(
                torch.cat(
                    [
                        (v if v is not None else torch.zeros_like(p)).flatten()
                        for p, v in zip(params, gs, strict=True)
                    ]
                )
            )
    return torch.stack(differences).sum(0) / total, torch.stack(candidates).sum(
        0
    ) / total


def fit(model: ResidualLM, device: str) -> dict[str, float]:
    sample = examples("validation", 16)
    t, a = gradients(model, sample[:8], device)
    z, b = gradients(model, sample[8:], device)
    coef = t.dot(a) / a.dot(a)
    resid = (z - coef * b).norm()
    fit_nn = 1 - ((z - coef.clamp_min(0) * b).norm() / z.norm()).square()
    return dict(
        coef=coef.item(),
        r2=(1 - (resid / z.norm()).square()).item(),
        nonnegative_r2=fit_nn.item(),
        target_norm=z.norm().item(),
        candidate_norm=b.norm().item(),
        residual_norm=resid.item(),
    )


def training_batches(raw: bytes, seed: int, steps: int, device: str) -> Tensor:
    train = torch.tensor(list(raw), dtype=torch.uint8, device=device)
    rng = torch.Generator().manual_seed(27000 + seed)
    starts = torch.randint(len(raw) - 96, (steps, 16), generator=rng).to(device)
    return train[starts[:, :, None] + torch.arange(97, device=device)].long()


def train_model(
    model: ResidualLM, batches: Tensor, skip: bool, coefficient: float = 0.0
) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    for ids in batches:
        logits, penalty = model(ids[:, :-1], skip, measure_identity=coefficient != 0.0)
        loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
        if penalty is not None:
            loss = loss + coefficient * penalty.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def run(seed: int, steps: int, device: str, output: Path) -> None:
    torch.manual_seed(seed)
    initial = ResidualLM().to(device)
    raw = training_bytes()
    batches = training_batches(raw, seed, steps, device)
    test = examples("test")
    arms = {}
    for name, skip in (("plain", False), ("residual", True)):
        model = copy.deepcopy(initial)
        start_bpb = test_bpb(model, skip, test, device)
        train_model(model, batches, skip)
        arms[name] = dict(
            initial_test_bpb=start_bpb, test_bpb=test_bpb(model, skip, test, device)
        )
        if not skip:
            arms[name]["fit"] = fit(model, device)
        logging.info("seed=%d arm=%s test_bpb=%.4f", seed, name, arms[name]["test_bpb"])
    save(
        output,
        dict(
            seed=seed,
            steps=steps,
            device=device,
            width=64,
            depth=4,
            params=sum(p.numel() for p in initial.parameters()),
            revision=REVISION,
            train_hash=digest(raw),
            torch_version=torch.__version__,
            arms=arms,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output", type=Path, required=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    run(**vars(ap.parse_args()))

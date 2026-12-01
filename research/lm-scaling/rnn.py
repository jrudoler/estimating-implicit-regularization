"""Paired byte-level LSTM training and held-out dropout gradient recovery."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from probe import (
    REVISION,
    bits_per_byte,
    digest,
    examples,
    finite_gap,
    fisher,
    save,
    score_readout,
    training_bytes,
)

LOG = logging.getLogger(__name__)
Q = 0.2


class ByteLM(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(256, width)
        self.lstm = nn.LSTM(width, width, batch_first=True)
        self.head = nn.Linear(width, 256)

    def forward(self, ids: Tensor) -> Tensor:
        return self.lstm(self.embedding(ids))[0]


def inputs(example: tuple[int, str, str], device: str) -> tuple[Tensor, int]:
    _, prefix, text = example
    ids = torch.tensor(list((prefix + text).encode()), device=device).unsqueeze(0)
    return ids, len(prefix.encode()) - 1


@torch.no_grad()
def evaluate(
    model: ByteLM, sample: list[tuple[int, str, str]], device: str, probe: bool
) -> list[dict]:
    rows = []
    for ex in sample:
        ids, offset = inputs(ex, device)
        h = model(ids[:, :-1])[:, offset:, :]
        target = ids[:, offset + 1 :]
        rng = torch.Generator(device=device).manual_seed(6711 + ex[0])
        row = score_readout(h, target, model.head, target.numel(), Q, 8, rng, probe)
        rows.append(dict(article=ex[0], hash=digest((ex[1] + ex[2]).encode()), **row))
    return rows


def gradient_set(
    model: ByteLM, sample: list[tuple[int, str, str]], device: str
) -> tuple[Tensor, Tensor, Tensor]:
    """Average token gradients before fitting or computing a residual norm."""
    stats: Tensor | None = None
    total_tokens = 0
    for ex in sample:
        ids, offset = inputs(ex, device)
        h = model(ids[:, :-1])[:, offset:, :]
        logp = model.head(h).log_softmax(-1)
        losses = [fisher(h, model.head, Q, logp).sum()]
        for base in (1721, 98311):
            rng = torch.Generator(device=device).manual_seed(base + ex[0])
            losses.append(finite_gap(h, model.head, Q, logp, 16, rng).sum())
        grads = []
        for i, loss in enumerate(losses):
            g = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=i < 2)
            grads.append(torch.cat([v.detach().flatten() for v in g]))
        block = torch.stack(grads)
        stats = block if stats is None else stats + block
        total_tokens += h.shape[1]
    if stats is None:
        raise ValueError("Empty gradient sample")
    a, b, c = (stats / total_tokens).unbind()
    return a, b, c


def gradient_fit(
    model: ByteLM, sample: list[tuple[int, str, str]], device: str
) -> dict:
    a, y, _ = gradient_set(model, sample[:8], device)
    b, z, repeat = gradient_set(model, sample[8:], device)
    ridge = torch.cat([p.detach().flatten() for p in model.parameters()]) * 2
    out = dict(
        target_norm=z.norm().item(),
        replicate_cosine=F.cosine_similarity(z, repeat, dim=0).item(),
    )
    for name, train, test in (("fisher", a, b), ("ridge", ridge, ridge)):
        coef = train.dot(y) / train.dot(train)
        resid = (z - coef * test).norm()
        out[name] = dict(
            coef=coef.item(),
            residual_norm=resid.item(),
            r2=(1 - (resid / z.norm()).square()).item(),
        )
    out["theory_r2"] = (1 - (z - b).square().sum() / z.square().sum()).item()
    return out


def run(width: int, seed: int, arm: str, steps: int, device: str, output: Path) -> None:
    torch.manual_seed(seed)
    model = ByteLM(width).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    rng = torch.Generator().manual_seed(27000 + seed)
    raw = training_bytes()
    train = torch.tensor(list(raw), dtype=torch.uint8, device=device)
    offsets = torch.arange(97, device=device)
    val = examples("validation", 48)
    test = examples("test")
    checkpoints = {}
    for step in range(1, steps + 1):
        starts = torch.randint(len(train) - 96, (16,), generator=rng).to(device)
        tokens = train[starts[:, None] + offsets].long()
        h = model(tokens[:, :-1])
        targets = tokens[:, 1:].reshape(-1)
        if arm == "averaged":
            # One shared hidden trajectory, with independent output masks.
            masked_losses = [
                F.cross_entropy(model.head(F.dropout(h, Q)).flatten(0, 1), targets)
                for _ in range(16)
            ]
            loss = torch.stack(masked_losses).mean()
        else:
            logits = model.head(F.dropout(h, Q) if arm == "dropout" else h)
            loss = F.cross_entropy(logits.flatten(0, 1), targets)
            if arm == "explicit":
                loss = loss + fisher(h, model.head, Q, logits.log_softmax(-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in {200, steps}:
            v = evaluate(model, val[:32], device, True)
            t = evaluate(model, test, device, False)
            entry = dict(validation=v, test=t, last_batch_objective=loss.item())
            if arm == "dropout":
                entry["gradient_fit"] = gradient_fit(model, val[32:], device)
            checkpoints[str(step)] = entry
            LOG.info(
                "width=%d seed=%d arm=%s step=%d test_bpb=%.4f",
                width,
                seed,
                arm,
                step,
                bits_per_byte(t, "loss_nats"),
            )
    save(
        output,
        dict(
            width=width,
            seed=seed,
            arm=arm,
            steps=steps,
            q=Q,
            torch=torch.__version__,
            device=device,
            params=sum(p.numel() for p in model.parameters()),
            training_hash=digest(raw),
            revision=REVISION,
            train_bytes=len(raw),
            checkpoints=checkpoints,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument(
        "--arm", choices=["clean", "dropout", "explicit", "averaged"], required=True
    )
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    run(**vars(args))

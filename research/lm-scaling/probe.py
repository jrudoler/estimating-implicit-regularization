"""WikiText article sampling and linear softmax readout diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


def corpus(split: str) -> list[str]:
    """Read the pinned Arrow export, or fetch the pinned release via datasets."""
    if cache := os.environ.get("WIKITEXT_ARROW_DIR"):
        from pyarrow import ipc

        directory = Path(cache)
        info = json.loads((directory / "dataset_info.json").read_text())
        sources = info["download_checksums"]
        if info["config_name"] != "wikitext-2-raw-v1" or not any(
            REVISION in name for name in sources
        ):
            raise ValueError("Expected the pinned WikiText-2 raw release")
        return (
            ipc.open_stream(directory / f"wikitext-{split}.arrow")
            .read_all()["text"]
            .to_pylist()
        )
    from datasets import load_dataset

    return list(
        load_dataset(
            "Salesforce/wikitext", "wikitext-2-raw-v1", revision=REVISION, split=split
        )["text"]
    )


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def examples(split: str, count: int = 32) -> list[tuple[int, str, str]]:
    """One passage per randomly selected article. Use the validation suffix for gradient fits."""
    articles: dict[int, list[str]] = {}
    article = -1
    for row in corpus(split):
        line = row.strip()
        if re.fullmatch(r"= [^=].*? =", line) and not line.endswith("= ="):
            article += 1
            articles[article] = []
        elif article >= 0 and not line.startswith("=") and len(line) >= 192:
            articles[article].append(line)
    rng = random.Random(3901 if split == "validation" else 3902)
    ids = sorted(k for k, lines in articles.items() if lines)
    rng.shuffle(ids)
    if len(ids) < count:
        raise ValueError(f"Only {len(ids)} eligible articles in {split}")
    result = []
    for k in ids[:count]:
        line = rng.choice(articles[k])
        start = rng.randrange(len(line) - 192 + 1)
        excerpt = line[start : start + 192]
        result.append((k, excerpt[:64], excerpt[64:]))
    return result


def training_bytes() -> bytes:
    lines = [x for x in corpus("train") if x.strip() and not x.strip().startswith("=")]
    random.Random(673).shuffle(lines)
    return "\n".join(lines).encode("utf8")[:262144]


def coordinate_curvature(h: Tensor, head: nn.Linear, logp: Tensor) -> Tensor:
    """Per-coordinate contractions before multiplying by the dropout variance."""
    p = logp.exp()
    w = head.weight
    var = p @ w.square() - (p @ w).square()
    return h.square() * var


def fisher(h: Tensor, head: nn.Linear, q: float, logp: Tensor) -> Tensor:
    """Second-order increase in NLL per position (all terms differentiable)."""
    return coordinate_curvature(h, head, logp).sum(-1) * (0.5 * q / (1 - q))


def finite_gap(
    h: Tensor,
    head: nn.Linear,
    q: float,
    logp: Tensor,
    draws: int,
    generator: torch.Generator,
    protected: int | None = None,
) -> Tensor:
    """Unbiased estimate of E KL(p_clean || p_noisy) with the linear term removed."""
    p = logp.exp()
    total = torch.zeros_like(h[..., 0])
    for _ in range(draws):
        keep = torch.rand(h.shape, generator=generator, device=h.device) >= q
        noise = keep.to(h.dtype) / (1 - q) - 1
        if protected is not None:
            noise[..., protected] = 0
        delta = F.linear(h * noise, head.weight)
        total = total + torch.logsumexp(logp + delta, dim=-1) - (p * delta).sum(-1)
    return total / draws


def score_readout(
    h: Tensor,
    target: Tensor,
    head: nn.Linear,
    nbytes: int,
    q: float,
    draws: int,
    rng: torch.Generator,
    probe: bool,
) -> dict[str, int | float]:
    logp = head(h).log_softmax(-1)
    selected = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    row = dict(
        nbytes=nbytes,
        tokens=target.numel(),
        loss_nats=float(-selected.sum()),
        correct=int((logp.argmax(-1) == target).sum()),
    )
    if probe:
        row.update(
            gap_nats=float(finite_gap(h, head, q, logp, draws, rng).sum()),
            fisher_nats=float(fisher(h, head, q, logp).sum()),
            entropy_nats=float(-(logp.exp() * logp).sum()),
        )
    return row


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, allow_nan=False, indent=1) + "\n")
    temporary.replace(path)


def bits_per_byte(rows: list[dict], key: str) -> float:
    return sum(x[key] for x in rows) / (math.log(2) * sum(x["nbytes"] for x in rows))

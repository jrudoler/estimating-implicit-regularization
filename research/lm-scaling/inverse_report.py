"""Compare actual-dropout endpoints to paired clean and inferred-penalty retrainings."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Callable
from pathlib import Path
from statistics import mean

import torch
from torch import Tensor
from torch.nn import functional as F

from core.scalar_estimation import parameters64
from inverse_endpoint import CHECKPOINTS, RATES, ROOT, clean_dataset, load_model
from probe import examples
from rnn import ByteLM, inputs


def write_table(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def pred_comparison(
    target: Callable[[Tensor, int], Tensor],
    other: Callable[[Tensor, int], Tensor],
    batches: list[tuple[Tensor, int]],
) -> dict:
    target_nll, other_nll, kl, disagree, n = 0.0, 0.0, 0.0, 0, 0
    for ids, offset in batches:
        labels = ids[:, offset + 1 :].reshape(-1)
        a = target(ids, offset).flatten(0, 1).log_softmax(-1)
        b = other(ids, offset).flatten(0, 1).log_softmax(-1)
        target_nll += F.nll_loss(a, labels, reduction="sum").item()
        other_nll += F.nll_loss(b, labels, reduction="sum").item()
        kl += (a.exp() * (a - b)).sum().item()
        disagree += (a.argmax(-1) != b.argmax(-1)).sum().item()
        n += labels.numel()
    return dict(
        target_bpb=target_nll / n / math.log(2),
        other_bpb=other_nll / n / math.log(2),
        kl_nats=kl / n,
        disagree=disagree / n,
    )


def readout(model: ByteLM) -> Callable[[Tensor, int], Tensor]:
    return lambda ids, offset: model.head(model(ids[:, :-1])[:, offset:])


def run(root: Path, reports: Path, extended: bool) -> None:
    step_final = 9600 if extended else CHECKPOINTS[-1]
    if extended:
        root = root / "continuation"
        reports = reports / "continuation"
    reports.mkdir(parents=True, exist_ok=True)
    fits, comparisons = [], []
    data = clean_dataset("cpu")
    training = [(seq, 0) for seq in data.split(32)]
    test = [inputs(ex, "cpu") for ex in examples("test")]
    for seed in (1, 2, 3):
        for arm, q in RATES.items():
            content = json.loads((root / f"{seed}-{arm}" / "result.json").read_text())
            for step, entry in content["fits"].items():
                fits.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        step=int(step),
                        reference=0.25 if arm == "explicit" else q / (1 - q),
                        **entry,
                        train_objective_last_200=content["objective_200step_means"][
                            step
                        ],
                    )
                )
        target = load_model(root / f"{seed}-high" / f"{step_final}.pt", "cpu")
        torch.manual_seed(seed)
        displacement = (parameters64(target) - parameters64(ByteLM(64))).norm().item()
        for arm in ("zero", "replacement"):
            other = load_model(root / f"{seed}-{arm}" / f"{step_final}.pt", "cpu")
            dist = (parameters64(other) - parameters64(target)).norm().item()
            row = dict(
                seed=seed,
                arm=arm,
                weight_distance=dist,
                target_displacement=displacement,
                relative_to_displacement=dist / displacement,
            )
            for label, sample in (("train", training), ("test", test)):
                row.update(
                    {
                        f"{label}_{k}": v
                        for k, v in pred_comparison(
                            readout(target), readout(other), sample
                        ).items()
                    }
                )
            comparisons.append(row)
    write_table(reports / "endpoint-fits.csv", fits)
    write_table(reports / "replacement.csv", comparisons)
    rows = [
        f"# Clean-gradient inverse results at {step_final:,} updates",
        "",
        "All gradients use every training target at the saved endpoint, with dropout disabled. The estimator fits a nonnegative coefficient on the rate-independent curvature penalty. R² is the proportion of the squared full clean-training gradient that coefficient cancels. Reported norm columns are seed means. R² is computed per seed before averaging.",
        "",
        "| Training arm | Reference λ | Fitted λ | Equivalent q | Gradient R² (mean, seed range) | Clean gradient norm | Remaining norm | Ridge R² |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in RATES:
        group = [r for r in fits if r["arm"] == arm and r["step"] == step_final]
        scores = [x["r2"] for x in group]
        cols = [
            arm,
            f"{group[0]['reference']:.3f}",
            f"{mean(x['coefficient'] for x in group):.3f}",
            f"{mean(x['equivalent_rate'] for x in group):.3f}",
            f"{mean(scores):.3f} ({min(scores):.3f}–{max(scores):.3f})",
        ]
        cols += [
            f"{mean(x[k] for x in group):.4f}"
            for k in ("clean_grad_norm", "residual_norm", "ridge_r2")
        ]
        rows.append("| " + " | ".join(cols) + " |")
    rows.extend(
        [
            "",
            "## Estimated-penalty replacement",
            "",
            "The target used actual 20% dropout. Each replacement uses that seed's endpoint estimate and the paired initialization. The weight distance is divided by the target's distance from initialization. Predictive KL is measured from the dropout target to the retrained model.",
            "",
            "| Comparator | Relative weight distance | Train disagreement | Test disagreement | Train KL (nats) | Test KL (nats) | Test BPB (comparator) | Test BPB (target) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in ("zero", "replacement"):
        group = [r for r in comparisons if r["arm"] == arm]
        values = [
            mean(x[k] for x in group)
            for k in (
                "relative_to_displacement",
                "train_disagree",
                "test_disagree",
                "train_kl_nats",
                "test_kl_nats",
                "test_other_bpb",
                "test_target_bpb",
            )
        ]
        rows.append("| " + arm + " | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    rows.extend(
        [
            "",
            "[Per-seed fits and checkpoint sensitivity](endpoint-fits.csv) · [Paired retraining results](replacement.csv)",
        ]
    )
    (reports / "RESULTS.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--extended", action="store_true")
    ap.add_argument(
        "--reports", type=Path, default=Path(__file__).resolve().parent / "inverse"
    )
    run(**vars(ap.parse_args()))

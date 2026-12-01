"""Package the original measurements and regenerate every pilot result table."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from probe import bits_per_byte

HERE = Path(__file__).resolve().parent
WIDTHS = (64, 192, 512)
ARMS = ("clean", "dropout", "explicit")
PAIRS = (("pythia-1b", "pythia-2.8b"), ("qwen-0.5b", "qwen-1.5b"))


LADDERS = (
    ("pythia-160m", "pythia-410m", "pythia-1b", "pythia-2.8b"),
    ("qwen-0.5b", "qwen-1.5b", "qwen-3b", "qwen-7b"),
)


CHANNEL_MODELS = ("pythia-160m", "pythia-410m", "qwen-3b", "qwen-7b")


def pack(root: Path, out: Path) -> dict:
    files = [
        f"rnn/{w}-{s}-{a}.json"
        for w in WIDTHS
        for s in (1, 2, 3)
        for a in (*ARMS, "averaged")
    ]
    files += [f"pretrained/{m}.json" for pair in PAIRS for m in pair]
    files += [f"ladder/{m}.json" for family in LADDERS for m in family]
    files += [f"channels/{m}.json" for m in CHANNEL_MODELS]
    data = {name: json.loads((root / name).read_text()) for name in files}
    out.write_bytes(
        gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
    )
    return data


def interval(
    small: list[dict],
    large: list[dict],
    key: str,
    *,
    draws: int = 10000,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    if [(x["hash"], x["article"], x["nbytes"]) for x in small] != [
        (x["hash"], x["article"], x["nbytes"]) for x in large
    ]:
        raise ValueError("Unpaired articles")
    diff = np.array([b[key] - a[key] for a, b in zip(small, large, strict=True)])
    nb = np.array([x["nbytes"] for x in small]) * math.log(2)
    draw = np.random.default_rng(4112).integers(len(nb), size=(draws, len(nb)))
    lo, hi = np.quantile(
        diff[draw].sum(1) / nb[draw].sum(1), [alpha / 2, 1 - alpha / 2]
    )
    return diff.sum() / nb.sum(), lo, hi


def ladder_report(data: dict) -> list[str]:
    rows = [
        "",
        "## Four-size replication on fresh articles",
        "",
        "All eight base checkpoints were evaluated on WikiText-2 train articles reserved for this replication. The first 64 articles measure D, and a disjoint 64 measure clean BPB. These articles may overlap provider pretraining. F denotes the analytic prediction for D.",
        "",
        "| Checkpoint | Unique parameters | D | F | Predictive entropy | Clean BPB |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    metrics = {}
    for family in LADDERS:
        for model in family:
            m = data[f"ladder/{model}.json"]
            vals = [
                bits_per_byte(m["validation"], key)
                for key in ("gap_nats", "fisher_nats", "entropy_nats")
            ]
            bpb = bits_per_byte(m["test"], "loss_nats")
            metrics[model] = (vals[0], bpb)
            rows.append(
                f"| {model} | {m['params']:,} | "
                + " | ".join(f"{v:.5f}" for v in [*vals, bpb])
                + " |"
            )
    rows.extend(
        [
            "",
            "### Adjacent size comparisons",
            "",
            "Differences are larger minus smaller. The six D intervals use 100,000 paired article resamples with a two-sided Bonferroni correction for a nominal 95% simultaneous coverage. These percentile bootstrap intervals approximate evaluation-text uncertainty conditional on the selected checkpoints and mask draws. BPB differences are descriptive.",
            "",
            "| Smaller → larger | ΔD | Simultaneous interval | Δ clean BPB |",
            "|---|---:|---:|---:|",
        ]
    )
    for family in LADDERS:
        for low, high in zip(family, family[1:]):
            smaller, larger = (
                data[f"ladder/{m}.json"]["validation"] for m in (low, high)
            )
            delta, lower, upper = interval(
                smaller, larger, "gap_nats", draws=100000, alpha=0.05 / 6
            )
            dbpb = metrics[high][1] - metrics[low][1]
            rows.append(
                f"| {low} → {high} | {delta:+.5f} | [{lower:+.5f}, {upper:+.5f}] | {dbpb:+.5f} |"
            )
    concordant = 0
    for a in LADDERS[0]:
        for b in LADDERS[1]:
            da, pa = metrics[a]
            db, pb = metrics[b]
            concordant += int((da - db) * (pa - pb) > 0)
    rows.extend(
        [
            "",
            f"Across providers, lower D accompanies lower independent BPB in {concordant} of 16 Pythia–Qwen comparisons. These comparisons share checkpoints and evaluation text.",
        ]
    )
    return rows


def channel_report(data: dict) -> list[str]:
    rows = [
        "",
        "## Held-out coordinate protection",
        "",
        "The calibration panel selects the readout coordinate with the largest summed second-order contribution. On 64 separate articles we repeat the finite-mask measurement with that coordinate always at its clean value. A seeded random other coordinate controls for protecting any coordinate. Identical random masks pair the three interventions within each model.",
        "",
        "| Checkpoint | Selected coordinate (zero-based) | Share of analytic penalty | D, all eligible | D, top protected | D, random protected | Held-out D removed by protecting top |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in CHANNEL_MODELS:
        m = data[f"channels/{model}.json"]
        full, top, control = [
            bits_per_byte(m["test"], key) for key in ("all", "top", "random")
        ]
        rows.append(
            f"| {model} | {m['coordinate']} of {m['width']} | {100 * m['top_share']:.1f}% | {full:.5f} | {top:.5f} | {control:.5f} | {100 * (1 - top / full):.1f}% |"
        )
    return rows


def report(data: dict) -> str:
    rows = [
        "# Language-model pilot results",
        "",
        "WikiText-2 raw, 32 validation articles for the perturbation and 32 independent test articles for next-token performance. Each article supplies 64 Unicode characters of context and 128 scored characters. All rates are per original UTF-8 byte, using the total number of bytes as the denominator. Lower clean bits per byte (BPB) means better prediction.",
        "",
        "## LSTM intervention",
        "",
        "Means across three matched seeds after 800 updates (1,228,800 byte targets per run). D is the finite dropout penalty on validation, in bits per byte.",
        "",
        "| Width | Parameters | Clean test BPB | Dropout test BPB | Explicit test BPB | Clean D | Dropout D | Explicit D |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def rnn(w: int, s: int, a: str) -> dict:
        return data[f"rnn/{w}-{s}-{a}.json"]

    def values(w: int, a: str, split: str, key: str, step: str = "800") -> list[float]:
        return [
            bits_per_byte(rnn(w, s, a)["checkpoints"][step][split], key)
            for s in (1, 2, 3)
        ]

    for w in WIDTHS:
        metric = [
            mean(values(w, a, split, key))
            for split, key in [("test", "loss_nats"), ("validation", "gap_nats")]
            for a in ARMS
        ]
        rows.append(
            f"| {w} | {rnn(w, 1, 'clean')['params']:,} | "
            + " | ".join(f"{v:.4f}" for v in metric)
            + " |"
        )

    rows.extend(
        [
            "",
            "### Paired held-out performance effects",
            "",
            "Individual seed contrasts, in test BPB. A positive number means poorer prediction than the matched clean model.",
            "",
            "| Width | Dropout − clean (seeds 1, 2, 3) | Explicit − clean (seeds 1, 2, 3) |",
            "|---:|---|---|",
        ]
    )
    for w in WIDTHS:
        base = np.array(values(w, "clean", "test", "loss_nats"))
        contrasts = [
            np.array(values(w, a, "test", "loss_nats")) - base for a in ARMS[1:]
        ]
        rows.append(
            f"| {w} | "
            + " | ".join(", ".join(f"{v:+.4f}" for v in d) for d in contrasts)
            + " |"
        )

    rows.extend(
        [
            "",
            "### Mechanism recovery at moving checkpoints",
            "",
            "For each dropout-trained model fit one coefficient on eight validation articles, then score gradients averaged over eight other articles. The scaling observable uses a further 32 validation articles. The target is the expected change in the training-objective gradient at fixed weights. R² and cosine columns are means across seeds. The coefficient column shows the range across seeds. Fixed-coefficient R² uses the theoretical coefficient of one.",
            "",
            "| Step | Width | Fitted coefficient range | Held-out Fisher R² | Fixed-coefficient R² | Held-out ridge R² | Mask-replicate cosine |",
            "|---:|---:|---|---:|---:|---:|---:|",
        ]
    )
    for step in ("200", "800"):
        for w in WIDTHS:
            g = [
                rnn(w, s, "dropout")["checkpoints"][step]["gradient_fit"]
                for s in (1, 2, 3)
            ]
            coef = [v["fisher"]["coef"] for v in g]
            vals = [
                mean(v["fisher"]["r2"] for v in g),
                mean(v["theory_r2"] for v in g),
                mean(v["ridge"]["r2"] for v in g),
                mean(v["replicate_cosine"] for v in g),
            ]
            rows.append(
                f"| {step} | {w} | {min(coef):.3f}–{max(coef):.3f} | "
                + " | ".join(f"{v:.5f}" for v in vals)
                + " |"
            )

    rows.extend(
        [
            "",
            "### Training age and the sensitivity–performance relationship",
            "",
            "The same dropout-trained models are observed twice. Means across three seeds, on identical evaluation articles at both checkpoints.",
            "",
            "| Width | Validation D, step 200 | Validation D, step 800 | Test BPB, step 200 | Test BPB, step 800 |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for w in WIDTHS:
        stats = [
            mean(values(w, "dropout", split, key, step))
            for split, key in (("validation", "gap_nats"), ("test", "loss_nats"))
            for step in ("200", "800")
        ]
        rows.append(f"| {w} | " + " | ".join(f"{v:.4f}" for v in stats) + " |")
    rows.extend(
        [
            "",
            "## Exploratory mask-noise ablation",
            "",
            "Nine additional models used 16 independent output masks per minibatch. Each contrast pairs size, seed, initialization, data and update count. Positive single-mask minus 16-mask test BPB means worse independent test performance with a single mask. D is validation sensitivity measured with the same evaluation protocol in all arms.",
            "",
            "| Width | 16-mask test BPB | 16-mask D | Single-mask − 16-mask test BPB (seeds 1, 2, 3) | Single-mask − explicit test BPB (mean) |",
            "|---:|---:|---:|---|---:|",
        ]
    )
    for w in WIDTHS:
        avg = np.array(values(w, "averaged", "test", "loss_nats"))
        single = np.array(values(w, "dropout", "test", "loss_nats"))
        explicit = np.array(values(w, "explicit", "test", "loss_nats"))
        diffs = ", ".join(f"{v:+.4f}" for v in single - avg)
        sensitivity = mean(values(w, "averaged", "validation", "gap_nats"))
        rows.append(
            f"| {w} | {avg.mean():.4f} | {sensitivity:.4f} | {diffs} | {(single - explicit).mean():+.4f} |"
        )

    rows.extend(
        [
            "",
            "## Frozen pretrained checkpoints",
            "",
            "Each model was evaluated in float32 with eight readout masks per validation position at dropout probability 0.2. F is the analytic second-order penalty. Entropy is the clean predictive entropy on validation, expressed in bits per byte of the observed continuation. Scores use the provider tokenizer with a fixed context/continuation boundary.",
            "",
            "| Checkpoint | Unique parameters | Validation D | Validation F | Validation entropy | Clean test BPB |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for pair in PAIRS:
        for name in pair:
            m = data[f"pretrained/{name}.json"]
            vals = [
                bits_per_byte(m["validation"], k)
                for k in ("gap_nats", "fisher_nats", "entropy_nats")
            ] + [bits_per_byte(m["test"], "loss_nats")]
            rows.append(
                f"| {name} | {m['params']:,} | "
                + " | ".join(f"{v:.5f}" for v in vals)
                + " |"
            )
    rows.extend(
        [
            "",
            "### Larger minus smaller model",
            "",
            "Percentile 95% intervals use 10,000 paired resamples of the same 32 articles, conditional on the measured checkpoints and mask draws. They quantify uncertainty over evaluation articles, leaving training-seed and provider uncertainty open.",
            "",
            "| Family | Validation ΔD [95% interval] | Test ΔBPB [95% interval] |",
            "|---|---:|---:|",
        ]
    )
    for pair in PAIRS:
        a, b = (data[f"pretrained/{name}.json"] for name in pair)
        comparisons = []
        for split, key in (("validation", "gap_nats"), ("test", "loss_nats")):
            d, lo, hi = interval(a[split], b[split], key)
            comparisons.append(f"{d:+.5f} [{lo:+.5f}, {hi:+.5f}]")
        rows.append(f"| {pair[0].split('-')[0]} | " + " | ".join(comparisons) + " |")
    rows.extend(
        [
            "",
            "The compressed measurement archive includes per-article sufficient statistics, excerpt hashes, both RNN checkpoints, target and residual gradient norms, and all snapshot revisions. The companion progress log interprets the decision rules.",
        ]
    )
    if f"ladder/{LADDERS[0][0]}.json" in data:
        rows.extend(ladder_report(data))
    if f"channels/{CHANNEL_MODELS[0]}.json" in data:
        rows.extend(channel_report(data))
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--pack-from", type=Path, help="Build archive from the complete run directory"
    )
    ap.add_argument("--archive", type=Path, default=HERE / "measurements.json.gz")
    ap.add_argument("--report", type=Path, default=HERE / "RESULTS.md")
    args = ap.parse_args()
    data = (
        pack(args.pack_from, args.archive)
        if args.pack_from
        else json.loads(gzip.decompress(args.archive.read_bytes()))
    )
    args.report.write_text(report(data))

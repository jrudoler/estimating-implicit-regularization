"""Extract comparable attention+MLP statistics from the three historical JSON schemas."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def summarize(path: Path) -> dict:
    raw = path.read_bytes()
    data = json.loads(raw)
    estimates = data["ridge_estimates"]
    cfg = data["config"]
    row = dict(
        input=f"{path.parent.name}/{path.name}",
        sha256=hashlib.sha256(raw).hexdigest(),
        model=cfg["model_id"],
        revision=cfg.get("revision"),
        dtype=cfg["torch_dtype"],
        predicted_tokens=data["loss"]["predicted_tokens"],
        cross_entropy=data["loss"]["cross_entropy"],
        coefficient=None,
        cosine=None,
        r2=None,
        ci_low=None,
        ci_high=None,
    )
    if path.parent.name == "model_grid":
        groups = [estimates["groups"][k] for k in ("attention", "mlp")]
        w, g, dot = (
            sum(x[k] for x in groups)
            for k in ("theta_sq_norm", "grad_sq_norm", "theta_dot_grad")
        )
        row.update(
            coefficient=-dot / (2 * w),
            cosine=-dot / math.sqrt(w * g),
            r2=dot * dot / (w * g),
        )
    else:
        s = estimates["attention_plus_mlp"]
        row["coefficient"] = s["lambda_hat"]
        if path.parent.name == "chunk_grid":
            chunks = s["chunk_token_estimates"]
            (cosine,) = chunks["cosine_alignment_samples"]
            (r2,) = chunks["projection_r2_samples"]
            row.update(cosine=cosine, r2=r2)
        else:
            ci = s["bootstrap_batches"]
            row.update(ci_low=ci["ci95_lower"], ci_high=ci["ci95_upper"])
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    paths = [
        p
        for pattern in (
            "model_grid/*_wiki0001_50m.json",
            "chunk_grid/*_1m_chunk_fit_smoke.json",
            "bootstrap_grid/*_full_bootstrap.json",
        )
        for p in sorted(args.input.glob(pattern))
    ]
    if not paths:
        raise ValueError("No historical run JSONs matched")
    rows = [summarize(p) for p in paths]
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

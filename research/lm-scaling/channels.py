"""Select an output coordinate on calibration text and protect it on held-out text."""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

import torch

from pretrained import MODELS, load_checkpoint, readout_inputs
from probe import REVISION, coordinate_curvature, digest, examples, finite_gap, save


@torch.inference_mode()
def run(model: str, device: str, output: Path) -> None:
    lm, tok = load_checkpoint(model, device)
    head = lm.get_output_embeddings()
    texts = examples("train", 128)
    importance = torch.zeros(head.in_features, device=device, dtype=torch.float64)
    for i, (_, prefix, text) in enumerate(texts[:64]):
        h, _ = readout_inputs(lm, tok, prefix, text, device, i == 0)
        logp = head(h).log_softmax(-1)
        importance += coordinate_curvature(h, head, logp).sum(
            (0, 1), dtype=torch.float64
        )
    top = int(importance.argmax())
    random_other = random.Random(613).choice(
        [j for j in range(head.in_features) if j != top]
    )
    share = importance / importance.sum()
    rows = []
    for i, (key, prefix, text) in enumerate(texts[64:]):
        h, _ = readout_inputs(lm, tok, prefix, text, device, i == 0)
        logp = head(h).log_softmax(-1)
        row = dict(
            article=key,
            hash=digest((prefix + text).encode()),
            nbytes=len(text.encode()),
        )
        for cond, coordinate in (("all", None), ("top", top), ("random", random_other)):
            rng = torch.Generator(device=device).manual_seed(6711 + key)
            row[cond] = float(
                finite_gap(h, head, 0.2, logp, 8, rng, protected=coordinate).sum()
            )
        rows.append(row)
    save(
        output,
        dict(
            model=model,
            model_revision=MODELS[model][1],
            revision=REVISION,
            q=0.2,
            draws=8,
            dtype="float32",
            width=head.in_features,
            coordinate=top,
            random_coordinate=random_other,
            top_share=float(share[top]),
            random_share=float(share[random_other]),
            effective_coordinates=float(1 / share.square().sum()),
            test=rows,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(MODELS), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    run(**vars(parser.parse_args()))

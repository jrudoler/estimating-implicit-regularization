"""Evaluate a fixed readout perturbation on local, revision-pinned base LMs."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from probe import REVISION, bits_per_byte, digest, examples, save, score_readout

MODELS = {
    "pythia-160m": (
        "EleutherAI/pythia-160m-deduped",
        "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e",
    ),
    "pythia-410m": (
        "EleutherAI/pythia-410m-deduped",
        "c4fc8d586d62df497f1f9b69d66d3ca419992d3e",
    ),
    "qwen-3b": ("Qwen/Qwen2.5-3B", "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"),
    "qwen-7b": ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796"),
    "pythia-1b": (
        "EleutherAI/pythia-1b-deduped",
        "7199d8fc61a6d565cd1f3c62bf11525b563e13b2",
    ),
    "pythia-2.8b": (
        "EleutherAI/pythia-2.8b-deduped",
        "7d977fed8c4ce9649816af8cd5fe36a639cbe5b2",
    ),
    "qwen-0.5b": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "qwen-1.5b": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
}


def load_checkpoint(
    model: str, device: str
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    repo, revision = MODELS[model]
    directory = (
        Path(os.environ.get("LM_SNAPSHOT_ROOT", "."))
        / ("models--" + repo.replace("/", "--"))
        / "snapshots"
        / revision
    )
    source = str(directory) if directory.is_dir() else repo
    tok = AutoTokenizer.from_pretrained(source, revision=revision)
    logging.info("Loading %s at %s", repo, revision)
    lm = AutoModelForCausalLM.from_pretrained(
        source, revision=revision, dtype=torch.float32, device_map={"": device}
    ).eval()
    return lm, tok


def readout_inputs(
    lm: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    prefix: str,
    text: str,
    device: str,
    verify: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Condition on exactly the same raw prefix and score every byte of the continuation.
    # Tokenize the two fields separately to keep the boundary fixed across vocabularies.
    prefix_ids = tok.encode(prefix, add_special_tokens=False)
    targets = tok.encode(text, add_special_tokens=False)
    seq = prefix_ids + targets
    if tok.decode(seq, clean_up_tokenization_spaces=False) != prefix + text:
        raise ValueError("Tokenizer changed the evaluation passage")
    x = torch.tensor(seq, device=device).unsqueeze(0)
    hidden = lm.base_model(input_ids=x[:, :-1], use_cache=False).last_hidden_state
    if verify:
        expected = lm(input_ids=x[:, :-1], use_cache=False).logits
        torch.testing.assert_close(
            lm.get_output_embeddings()(hidden), expected, rtol=1e-4, atol=1e-4
        )
    return hidden[:, len(prefix_ids) - 1 :], x[:, len(prefix_ids) :]


@torch.inference_mode()
def run(model: str, device: str, output: Path, panel: str) -> None:
    repo, revision = MODELS[model]
    lm, tok = load_checkpoint(model, device)
    head = lm.get_output_embeddings()
    result = {}
    if panel == "ladder":
        fresh = examples("train", 128)
        sets = {"validation": fresh[:64], "test": fresh[64:]}
    else:
        sets = {role: examples(role) for role in ("validation", "test")}
    for split, passages in sets.items():
        data = []
        for i, (key, prefix, text) in enumerate(passages):
            h, targets = readout_inputs(lm, tok, prefix, text, device, i == 0)
            rng = torch.Generator(device=device).manual_seed(6711 + key)
            row = score_readout(
                h,
                targets,
                head,
                len(text.encode()),
                0.2,
                8,
                rng,
                split == "validation",
            )
            data.append(dict(article=key, hash=digest((prefix + text).encode()), **row))
        result[split] = data
        logging.info(
            "%s %s clean bits/byte %.4f", model, split, bits_per_byte(data, "loss_nats")
        )
    save(
        output,
        dict(
            model=model,
            panel=panel,
            corpus_split="train" if panel == "ladder" else "validation/test",
            repo=repo,
            model_revision=revision,
            revision=REVISION,
            params=sum(p.numel() for p in lm.parameters()),
            torch=torch.__version__,
            transformers=transformers.__version__,
            dtype="float32",
            device=device,
            q=0.2,
            draws=8,
            **result,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(MODELS), required=True)
    parser.add_argument("--panel", choices=("pilot", "ladder"), default="pilot")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    run(**vars(parser.parse_args()))

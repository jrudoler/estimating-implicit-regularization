# Language-model regularization experiments

[Clean endpoint inverse test](inverse/README.md) · [Residual-connection pilot](residual/README.md) · [Design and literature](PLAN.md) · [Earlier LLM ridge experiments](AUDIT.md) · [Progress and decisions](PROGRESS.md) · [Numerical results](RESULTS.md)

Run commands from the repository root. The dedicated Snakefile trains the 27 original LSTMs and nine mask-averaged controls and measures the four-checkpoint pilot and eight-checkpoint replication across two Transformer families. It writes per-run JSON to `data/generated/lm_scaling/`. Each result is published locally only after its run completes. In the commands below, a project environment provisioned with `uv sync --group dev` supplies the dependencies.

```bash
uv run pytest -q research/lm-scaling/test_probe.py
uv run snakemake -s research/lm-scaling/Snakefile --cores 1
uv run python research/lm-scaling/summarize.py --pack-from data/generated/lm_scaling
```

To regenerate the numerical report from the compressed measurements shipped on the branch, use:

```bash
uv run python research/lm-scaling/summarize.py
```

The default data loader resolves the pinned Salesforce WikiText revision. To reuse an existing export, set `WIKITEXT_ARROW_DIR` to its prepared `wikitext-2-raw-v1/0.0.0/<revision>` directory. Set `LM_SNAPSHOT_ROOT` to a local Hugging Face cache containing the model snapshot directories, or allow Transformers to load the pinned revisions from the Hub. The experiment uses unquantized float32 model evaluation and one GPU at a time per worker.

For Slurm, create the project-relative log directory first. The submission directory becomes the job's working directory. Set `LM_PYTHON` to the project environment's Python if it lives outside the checkout. The RNN array index picks one width and seed, then runs all three paired arms. The pretrained job evaluates four snapshots sequentially.

```bash
mkdir -p logs/slurm
sbatch research/lm-scaling/run.sbatch pretrained
sbatch --array=0-8%2 research/lm-scaling/run.sbatch rnn
sbatch --array=0-8%2 research/lm-scaling/run.sbatch averaged
sbatch --mem=72G --array=0-7%2 research/lm-scaling/run.sbatch ladder
sbatch --mem=72G --array=0-3%2 research/lm-scaling/run.sbatch channels
```

The old ridge audit can also be reproduced with the three historical JSON directories from the earlier checkout:

```bash
uv run python research/lm-scaling/audit.py --input data/generated/olmo_ridge_estimation --out research/lm-scaling/legacy-ridge.csv
```

The numerical archive stores measured losses, probabilities summarized as entropies, gradient diagnostics and article identifiers and hashes. It excludes full text and model weights. Input sampling, score normalization and the paired bootstrap are specified in code.

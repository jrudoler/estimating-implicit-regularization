# Recovering output-dropout strength from clean endpoint gradients

## Design recorded before training

The previous 93–98% score measures the gradient difference when dropout can be switched on. The paper's inverse problem instead observes a trained endpoint and the clean empirical training loss. The statistic in this experiment only receives model weights and the clean training examples.

Use the earlier width-64 byte LSTM to correct the dropout example. Fix the empirical dataset to 512 WikiText training windows of 32 next-byte targets so that the clean loss and its gradient can be integrated over the complete training set. This changes the sampling protocol from the initial pilot, whose weights were not saved. Pair initialization and minibatch order across three seeds and four arms. Train three models per seed with actual independent output dropout at rates 0, 0.1 and 0.2, and an explicit positive control with coefficient 0.25. Use Adam without weight decay, batch size 32, and 4,800 updates. The learning rate starts at 0.002 and decreases tenfold at steps 3,201 and 4,001. Save checkpoints at 800, 3,200, 4,000 and 4,800 steps to inspect sensitivity to training duration. The budget and schedule are fixed without inspecting estimates.

Define B as half the token-average sum of h_j² Var_p(W_kj) over output coordinates. Its scale contains no dropout probability. For actual dropout the second-order reference coefficient is λ = q/(1−q). At each endpoint, project the negative full clean empirical loss gradient onto the gradient of B. Retain the signed and positive-constrained coefficient, the equivalent rate λ/(1+λ) for the constrained fit, both gradient norms and residual R². Use all trainable parameters and accumulate gradients in double precision. A rate estimate near the training setting can coexist with a small fraction of the gradient explained. The expected dropout loss is only approximately clean loss plus λB.

Report all seeds and arms. The no-dropout arm measures the false signal and the explicit arm tests recovery of a known coefficient under the same optimization schedule. For each actual 0.2 endpoint, retrain from the paired initialization using just the **estimated** coefficient on B. Compare clean next-token test loss and agreement with the original model on the same independent 32 WikiText articles, including the clean-training baseline. Realized training-loss windows and changes in the last checkpoints give budget-sensitivity diagnostics. Fixed-budget endpoints need not be stationary.

## Evaluation and reproduction

The primary score is the manuscript's uncentered gradient R² at the endpoint, with a zero regularizer as baseline. Average the full-data gradients first. Compute 1 − ||g + λ̂a||² / ||g||², where g is the clean training-loss gradient and a is the unit-penalty gradient at the same weights. Also report the original and remaining gradient norms, the rate-independent scalar ridge comparator, and R² at every saved checkpoint. For retraining, compare weight distance, predictive disagreement, predictive KL and clean bits per byte against the original dropout model, on both the training data and the fixed test panel. The matched unregularized retraining provides a baseline.

From the repository root, with the pinned WikiText cache and Python environment as described in the parent README:

```bash
sbatch research/lm-scaling/inverse/train.sbatch
# After the array finishes
PYTHONPATH=src uv run python research/lm-scaling/inverse_report.py
```

A test disables the dropout operation and compares the reported residual norm to direct differentiation of the full clean regularized objective. Checkpoints are stored under data/generated/lm_scaling/inverse; each fit is computed after loading the saved weights into a fresh model.

## Fixed terminal-rate continuation specified after the primary analysis

At 20% dropout the mean full clean-gradient R² was 0.431 at step 4,000 and 0.802 at step 4,800. Preserve the primary 4,800-step results. Repeat the prefix with the same state initialization and optimization schedule, verify agreement with the saved primary endpoints, then continue all four arms for a further 4,800 updates at the same terminal learning rate. Score all seeds at step 9,600, independent of the observed R², and retrain the replacement using each extended endpoint's fitted coefficient at the same longer budget. This tests sensitivity to optimization duration without selecting checkpoints by fit.

The continuation uses the same commands with `--extended` appended to the Slurm script arguments and the reporting command. The training script checks all 4,800-step parameter tensors against the original files before advancing the optimizer for each target and control. A replacement at the longer budget uses the newly fitted coefficient for its complete training run.

At 20% actual dropout, the penalty explained 80.2% of the squared clean gradient at 4,800 updates and 85.0% at 9,600. The remaining mean gradient norm at the longer budget was 0.0210, comparable to the 0.0256 mean clean gradient norm after ordinary training. The estimated coefficient drifted from 0.253 to 0.269 against a second-order reference of 0.250. Even the arm trained with an explicit 0.250 coefficient gave an estimate of 0.301 at 9,600 updates. These endpoints support substantial local cancellation and show the precision limit of coefficient recovery at the measured budgets. Retraining with the inferred penalty at 9,600 updates brought the predictions closer to the dropout model, with top-one test disagreement falling from 47.1% to 44.4%. [Primary fits](RESULTS.md) · [Continuation fits](continuation/RESULTS.md)

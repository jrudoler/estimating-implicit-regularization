# What happened in the LLM ridge branch?

The relevant branch is `origin/olmo-ridge-estimation` at `a36385f`. Its substantive scaling commit is `d33de04`, also retained by the local July backup. Compare `analysis/olmo_ridge_estimation/run.py`, its grid scripts and `docs/olmo_ridge_estimation.md` there. The source checkout retains per-run JSONs in `data/generated/olmo_ridge_estimation/{model_grid,chunk_grid,bootstrap_grid}`. The original experiment's decision to stop at the exact-gradient smoke test was justified.

## Numerical checks against saved measurements

| 1,048,064 predicted WikiText-103 tokens, float32 | Signed cosine (−g, θ), attention + MLP | Unconstrained projection R² |
| --- | ---: | ---: |
| Pythia deduped 1B | −0.00001420 | 2.02e−10 |
| Pythia deduped 2.8B | −0.0001554 | 2.41e−8 |
| OLMo 2 1B stage 1 | +0.00003707 | 1.37e−9 |
| OLMo 2 7B stage 1 final | −0.00007757 | 6.02e−9 |

Here R² permits either sign of the fitted coefficient. The conventional positive ridge constraint makes all three negative-cosine cases exactly zero fit. The ten 50M-token wiki-shard outputs tell a similar story: recombining the attention and MLP sufficient statistics gives R² between 4.66e−13 and 2.06e−7. The older summary and newest JSON can differ slightly for rerun model IDs. These bounds use the JSON. Each smoke estimate covers one contiguous chunk, so it measures fit on that text without quantifying between-document uncertainty.

The 15 full WikiText bootstrap runs estimate the projection numerator precisely. Fourteen of the 15 signed coefficients are negative. On Qwen2.5 the 0.5B, 1.5B, 3B, 7B, 14B estimates in units of 1e−7 are −12.08, −2.54, −3.31, −0.77, −1.52. Clean same-split token loss improves at every size, while lambda reverses twice. Qwen3 does have an ordered signed coefficient across its three points. The batch bootstrap retains the projected numerator without the full-corpus gradient norm; a narrow CI cannot certify goodness of fit. Full-gradient norms also cannot be recovered from a sum of per-chunk squared norms. Some larger historical runs used bfloat16, so the common-float32 exact smoke measurements are particularly valuable.

## Which assumptions failed or remain unidentified?

- The scalar least-squares computation is sound for its stated target. An isotropic direction accounts for virtually none of the gradient on the measured text. More tokens or parameters can make a nearly orthogonal projection precise. Neither sign nor precision establishes a regularization mechanism.
- A single wiki shard or WikiText is a proxy for a mixed training distribution. A checkpoint at the end of one training stage can still be moving. We cannot distinguish data mismatch, optimizer geometry, or a missing regularizer from that residual. OLMo's 1B and larger releases also differ in training budget and release date. No paired ablation was run.
- For raw λ, the loss normalization, parameter units, layer mix and denominator ||θ||² vary across models. AdamW decay and a Euclidean L2 objective can yield different updates under adaptive preconditioning. The old output field named weight-decay equivalent is an algebraic change of units, insufficient for identifying an AdamW coefficient. [Loshchilov & Hutter](https://arxiv.org/abs/1711.05101)
- The manuscript conclusions and scaling appendix (manuscript commit `126c590`) identify effective equation count, collinearity, and training access as bottlenecks. Its normalization appendix distinguishes scores on averaged gradients from averaged minibatch scores. For this extension we can observe a paired training mechanism directly and check its candidate direction out of sample. Positive controls, norm diagnostics and intervention/replacement should precede a provider sweep.

Use the old runs to rule out an explanation for these gradients. They supply no independent test-performance outcome or evidence for a universal coefficient.

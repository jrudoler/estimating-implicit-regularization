# Endpoint test for identity skips

Replay the four-block WikiText pilot at its original 400-update budget, with the same three seeds, both architectures, and the same ordered examples. For each seed the empirical loss gives each of the 614,400 next-byte training targets seen during optimization equal weight, including repeated exposures.

At the weights learned with the skips present, remove every skip and compute the full empirical loss gradient in the plain network. Fit a single nonnegative coefficient on the existing identity penalty, the average of half the squared difference between each block's transformation and its input across layers, hidden coordinates and token positions on the plain path. The estimator can access the plain model, its weights and the training examples. Report the signed coefficient, uncentered gradient R², gradient norms, a scalar ridge comparison, and the fraction of the squared gradient in the vocabulary head. The identity penalty has zero gradient in that head. Apply the same estimator to the weights learned without skips as a control.

Separately measure the original skip-enabled training gradient at its endpoint, to put the finite training budget in context. Retrain the plain model from the paired initialization with the coefficient inferred at the skip-trained endpoint. Compare training and test predictive KL and top-one disagreement, final weights, and clean test bits per byte with the skip-trained model. Use the paired plain model as the comparator. A zero coefficient gives exactly that comparator. There is no theoretical reference coefficient for this architecture. A poor fit here rejects this candidate at the observed endpoints and leaves other penalty families open.

## Reproduction

From the repository root, with the WikiText cache and environment described in the research README, the following command requests the four-CPU configuration of the pilot. Each job writes the two endpoint fits and both model comparisons in `data/generated/lm_scaling/residual/endpoint/<seed>.json`.

```bash
LM_DEVICE=cpu sbatch --array=1-3 --gres=none --job-name=lm_skip_endpoint research/lm-scaling/run.sbatch residual-endpoint
```

## Results at the pilot budget

All three runs reproduced the plain and skip-enabled test scores of the original pilot within 0.000001 bits per byte. The identity penalty explained **0% of the squared ablated loss gradient in every seed**. The signed coefficient was negative in each case. Increasing a positive identity penalty would increase the squared residual. Scalar ridge likewise explained 0%. The following norms include all 99,584 parameters.

| Seed | Signed coefficient | Nonnegative coefficient | Ablated gradient norm | Remaining norm |
|---:|---:|---:|---:|---:|
| 1 | −1.49 | 0 | 6.279 | 6.279 |
| 2 | −2.89 | 0 | 9.661 | 9.661 |
| 3 | −3.50 | 0 | 7.243 | 7.243 |

At the same weights, the mean loss-gradient norm with skips present was 0.348. Removing the skips raised it to 7.728. The vocabulary head accounted for 14.6% of the squared ablated gradient on average. The identity candidate could not act on the head, and its full gradient pointed against the required cancellation direction. Its fit at the plain-trained endpoints was also negligible (mean R² 0.00017).

With a fitted coefficient of zero in every seed, the explicit replacement was the paired plain model. Its mean test loss was 2.972 bits per byte, compared with 2.813 for the model with skips. They disagreed on 33.4% of training positions and 33.5% of test positions. The parameter distance between them averaged 1.09 times the skip model's distance from initialization. These measurements reject the positive identity penalty at 400 updates in this architecture. [Per-seed gradients, weights and predictions](endpoint-results.csv)

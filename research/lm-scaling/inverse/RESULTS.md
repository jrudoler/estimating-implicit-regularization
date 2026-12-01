# Clean-gradient inverse results at 4,800 updates

All gradients use every training target at the saved endpoint, with dropout disabled. The estimator fits a nonnegative coefficient on the rate-independent curvature penalty. R² is the proportion of the squared full clean-training gradient that coefficient cancels. Reported norm columns are seed means. R² is computed per seed before averaging.

| Training arm | Reference λ | Fitted λ | Equivalent q | Gradient R² (mean, seed range) | Clean gradient norm | Remaining norm | Ridge R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| zero | 0.000 | 0.001 | 0.001 | 0.007 (0.000–0.022) | 0.0231 | 0.0230 | 0.0221 |
| low | 0.111 | 0.112 | 0.100 | 0.716 (0.542–0.811) | 0.0452 | 0.0237 | 0.0062 |
| high | 0.250 | 0.253 | 0.202 | 0.802 (0.674–0.874) | 0.0523 | 0.0223 | 0.0046 |
| explicit | 0.250 | 0.234 | 0.189 | 0.859 (0.841–0.875) | 0.0544 | 0.0203 | 0.0045 |

## Estimated-penalty replacement

The target used actual 20% dropout. Each replacement uses that seed's endpoint estimate and the paired initialization. The weight distance is divided by the target's distance from initialization. Predictive KL is measured from the dropout target to the retrained model.

| Comparator | Relative weight distance | Train disagreement | Test disagreement | Train KL (nats) | Test KL (nats) | Test BPB (comparator) | Test BPB (target) |
|---|---:|---:|---:|---:|---:|---:|---:|
| zero | 0.9512 | 0.3386 | 0.4669 | 0.4243 | 0.6487 | 3.6120 | 3.4116 |
| replacement | 0.8641 | 0.3102 | 0.4332 | 0.2780 | 0.4782 | 3.5376 | 3.4116 |

[Per-seed fits and checkpoint sensitivity](endpoint-fits.csv) · [Paired retraining results](replacement.csv)

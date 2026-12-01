# Clean-gradient inverse results at 9,600 updates

All gradients use every training target at the saved endpoint, with dropout disabled. The estimator fits a nonnegative coefficient on the rate-independent curvature penalty. R² is the proportion of the squared full clean-training gradient that coefficient cancels. Reported norm columns are seed means. R² is computed per seed before averaging.

| Training arm | Reference λ | Fitted λ | Equivalent q | Gradient R² (mean, seed range) | Clean gradient norm | Remaining norm | Ridge R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| zero | 0.000 | 0.002 | 0.002 | 0.012 (0.000–0.031) | 0.0256 | 0.0254 | 0.0188 |
| low | 0.111 | 0.121 | 0.108 | 0.793 (0.784–0.812) | 0.0476 | 0.0217 | 0.0060 |
| high | 0.250 | 0.269 | 0.212 | 0.850 (0.832–0.871) | 0.0546 | 0.0210 | 0.0044 |
| explicit | 0.250 | 0.301 | 0.231 | 0.827 (0.797–0.867) | 0.0720 | 0.0294 | 0.0027 |

## Estimated-penalty replacement

The target used actual 20% dropout. Each replacement uses that seed's endpoint estimate and the paired initialization. The weight distance is divided by the target's distance from initialization. Predictive KL is measured from the dropout target to the retrained model.

| Comparator | Relative weight distance | Train disagreement | Test disagreement | Train KL (nats) | Test KL (nats) | Test BPB (comparator) | Test BPB (target) |
|---|---:|---:|---:|---:|---:|---:|---:|
| zero | 0.9502 | 0.3382 | 0.4711 | 0.4333 | 0.6717 | 3.6363 | 3.4283 |
| replacement | 0.8496 | 0.3066 | 0.4436 | 0.2776 | 0.4959 | 3.5468 | 3.4283 |

[Per-seed fits and checkpoint sensitivity](endpoint-fits.csv) · [Paired retraining results](replacement.csv)

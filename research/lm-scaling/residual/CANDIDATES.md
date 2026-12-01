# Candidate regularizers for residual connections

## Hypotheses recorded before fitting

Use the three existing width-64, four-block causal convolutional language-model seeds at step 400. The estimand is the gradient left by removing the skips at the skip-trained weights. All candidate functions and their derivatives are evaluated on the plain network. Write its block as h′ = LayerNorm(Fₗ(h)).

1. **Small branch responses.** He et al. reported smaller residual-branch responses in CIFAR ResNets (Fig. 7). In a skip block, setting the learned branch to zero leaves a path for the input. Penalize the mean squared pre-normalization branch output, `B_response = mean(F_l(h_l)^2)/2`. The prior pilot penalized the distance between F and its input. Here even a large input can have a zero-cost learned response. Post-block normalization in the pilot can absorb changes in branch scale, so the observed effect on the loss gradient is an empirical question. [He et al., CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf)
2. **Stable gradient magnitude.** An identity shortcut carries a component of an incoming gradient directly backward in the pre-activation formulation. In the plain block, let J be the Jacobian of the whole normalized block on one context and v an output vector with independent random signs. Penalize `B_gain = mean((||Jᵀv||/||v|| − 1)²)/2`. Its minimum gives unit directional gain. It penalizes both attenuation and amplification. The source provides an optimization motivation; post-addition normalization here changes the exact shortcut derivative. A random-direction gain only probes part of the Jacobian spectrum. [He et al., ECCV 2016](https://arxiv.org/abs/1603.05027) · [Tarnowski et al., AISTATS 2019](https://proceedings.mlr.press/v89/tarnowski19a.html)
3. **Stable gradient direction across nearby inputs.** Balduzzi et al. found that gradients at different inputs decorrelate with depth and that skip connections slow this effect. Define s(e) as the gradient of a random linear projection of all final logits with respect to the continuous input embeddings e. Penalize `B_direction = mean(1 − cos(s(e), s(e + 0.05u)))` with random sign perturbations u. Evaluate both gradients with the same logit projection, independently drawn for each example. This tests whether nearby contexts give coherent sensitivities and can act on the readout as well as the blocks. The perturbation is 0.05 in embedding-coordinate units. [Balduzzi et al., ICML 2017](https://proceedings.mlr.press/v70/balduzzi17b.html)
4. **Useful short prediction paths.** Veit et al. found that shorter paths carried much of the gradient in a deep ResNet. Use the existing vocabulary head to predict the next byte from each intermediate normalized block output, and penalize their average cross-entropy `B_shallow = mean_l CE(W h_l + b, y)` for depths 1 through 3. This gives supervised gradients a shorter route to the early blocks and can act on the readout. It is a proxy for short paths, and the final-head loss is excluded. Sharing the head introduces no extra predictive parameters. [Veit et al., NeurIPS 2016](https://proceedings.neurips.cc/paper_files/paper/2016/hash/37bc2f75bf1bcfe8450a1a41c200364c-Abstract.html) · [Lee et al., AISTATS 2015](https://proceedings.mlr.press/v38/lee15a.html)

## Fit and replacement

Fit R = Σ λ_k B_k with one nonnegative coefficient per mechanism, shared across depths. Fit each candidate alone and all four together. Against g, the full plain training-loss gradient, minimize ||g + Σ λ_k ∇B_k||². Record the manuscript's uncentered gradient R², the residual norm and the coefficient vector for all seeds. The 400 ordered minibatches include 614,400 next-byte targets per seed. For the two probe expectations, use one fixed draw per example and per applicable block, regenerated from a deterministic batch seed. Report a diagnostic fitting coefficients on even-indexed minibatches and scoring them on the odd-indexed minibatches with their own probe draws. Those halves share a training corpus and an endpoint.

Use the paired plain-trained endpoint as a control for specificity. At each skip-trained endpoint, retrain the plain network from its paired initialization with the jointly fitted coefficients, using the same examples, Adam settings, update count and probe schedule. Compare weights, predictions and test bits per byte to the skip-trained model and to the clean baseline. A high local fit and an accurate replacement are distinct claims. These are mechanistic hypotheses inspired by classification networks and tested here in a single small byte model.

## Reproducing the pilot

Run from the repository root in the project environment, with the WikiText cache configured as described in the research README. This array uses the same four-CPU configuration as the reference endpoints. Each seed writes coefficients, gradient fits and paired prediction comparisons to `data/generated/lm_scaling/residual/candidates/<seed>.json`.

```bash
LM_DEVICE=cpu sbatch --array=1-3 --gres=none --cpus-per-task=4 --mem=6G --job-name=lm_skip_candidates research/lm-scaling/run.sbatch residual-candidates
PYTHONPATH=src uv run pytest -q research/lm-scaling/test_residual_candidates.py
```

## Follow-up on the proposed mechanisms

The gradient-direction penalty had the largest individual R² in each seed (0.3–4.0%). Before comparing the property values, specify a paired descriptive check of all four proposed mechanisms. Use one 96-target window from each of the 32 existing test articles, starting at the first byte of the scored excerpt. Measure the four penalty values for each native architecture at the common initialization and at its own trained weights. For each seed pair use the same directions, perturbations, windows and readout projections. Use fresh probe seeds disjoint from fitting. A smaller value means smaller branch responses, gains nearer one, more consistent directions, or better shallow predictions respectively. These direct measurements test the premise behind each proposal. Only the earlier skip-removed endpoint calculation tests gradient cancellation.

## Endpoint and replacement results

The four-parameter family explained 1.76% of the squared ablated loss gradient at the skip-trained endpoints. The mean gradient norm fell from 7.728 to 7.647. Fitting on even-indexed batches and scoring on odd-indexed batches gave a mean R² of 1.74%. The direction penalty accounted for essentially all of this fit. Its fitted coefficient varied substantially by seed under the stated units. The columns below are percentages of the full squared loss gradient explained by nonnegative coefficients.

| Candidate | Seed 1 | Seed 2 | Seed 3 | Mean |
|---|---:|---:|---:|---:|
| Small branch responses | 0 | 0 | 0 | 0 |
| Stable gradient magnitude | 0.055 | 0 | 0 | 0.018 |
| Stable gradient direction | 0.301 | 4.036 | 0.947 | 1.761 |
| Shallow prediction loss | 0 | 0 | 0 | 0 |
| All four | 0.305 | 4.036 | 0.947 | 1.763 |

At the paired plain-trained endpoints the direction penalty explained 0% in all three seeds. The joint score in that control averaged 0.71%. All six full loss-gradient norms reproduced the corresponding previous endpoint measurements to within 0.000001. [Coefficients, per-seed fits and split diagnostics](candidate-fits.csv)

Retraining the plain model with the fitted coefficients made it a worse substitute for the skip model on average. Test loss increased from 2.972 to 3.038 bits per byte, against 2.813 for the skip model. Test predictive disagreement increased from 33.5% to 36.3%, and KL divergence from the skip model increased from 0.264 to 0.278 nats. Relative weight distance increased from 1.090 to 1.112. These results concern gradient-based substitution at a fixed budget of 400 updates in one post-normalized architecture. [Per-seed weight and prediction comparisons](candidate-replacement.csv)

## What the skips actually changed

The next table gives mean penalty values over 32 held-out windows and three seeds. Every trained skip model had gains closer to one, more consistent gradient directions, and lower intermediate prediction loss than its paired plain model. The direction penalty measures one minus cosine similarity, so both models had high absolute cosine similarity at the chosen small perturbation. The response-energy difference changed sign across seeds.

| Property | Initial plain | Initial skips | Trained plain | Trained skips |
|---|---:|---:|---:|---:|
| Half mean squared branch response | 0.02399 | 0.02247 | 0.19410 | 0.20522 |
| Half mean squared deviation from unit gradient gain | 0.002423 | 0.000123 | 0.071237 | 0.001210 |
| Gradient direction, 1 − cosine | 0.002203 | 0.000150 | 0.004851 | 0.001327 |
| Intermediate prediction loss (nats/byte) | 5.6724 | 5.6981 | 5.6708 | 3.0889 |

For this model, identity skips preserved gradient magnitudes even at initialization, and intermediate representations became much easier to decode during training. Those properties can be measured directly and followed across depths. Adding their scalar penalties to the plain model left almost the entire endpoint loss gradient unexplained. The direct comparison uses fresh probes and no coefficient fitting. Reproduce it by appending `--properties` to the training array command above. [Paired property values by seed](candidate-properties.csv)

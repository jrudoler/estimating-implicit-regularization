# Estimating the effect of identity skip connections

The architectural question concerns residual connections. The output-dropout experiment studies dropout at the vocabulary head. The original pilot below measures the signed difference between skip-on and skip-off gradients. A follow-up applies the paper's endpoint estimator to the ablated training-loss gradient at the skip-trained weights. [Endpoint design and results](ENDPOINT.md)

Four additional candidates test small branch responses, stable gradient gain and direction, and the usefulness of intermediate features for prediction. The experiments also measure each property directly in the native architectures on held-out text. [Candidate designs, sources and results](CANDIDATES.md)

## Pilot design recorded before training

Compare four-block causal convolutional byte language models on WikiText-2 raw. In each block use exactly the same learned transformation F and post-addition layer normalization N. Switch between h_next = N(h + F(h)) and h_next = N(F(h)). Pair initial parameters, minibatches and Adam settings across arms, with zero weight decay and dropout. Use width 64, three initialization seeds, 400 updates and the established training byte pool and 32 test excerpts. These choices estimate the total effect of the skip at fixed training exposure. The two architectures can represent different functions at their common parameter initialization. Record initialization and final losses.

As a separate gradient-matching question, ask whether preferring identity transformations explains the architectural effect. At the trained **plain** model's weights, compute the same-data target t = grad L_skip − grad L_plain by toggling all four skips without changing weights. Use as candidate R the mean of ||F(h) − h||²/(2d) over blocks and scored positions on the plain path, before normalization. Fit one signed scalar by projecting t onto grad R on eight validation articles. On eight disjoint articles report the uncentered residual R², the R² for the nonnegative coefficient, and gradient norms. A positive R² across seeds is a minimum condition for considering explicit replacement. A favorable test-loss contrast alone would not establish an implicit penalty. The target describes a local change in the raw loss gradient under an architectural switch. It does not model Adam's updates.

The identity skip is motivated by the original residual learning formulation and by the manuscript's discussion of parameter-free skips with shared weight coordinates. [He et al.](https://arxiv.org/abs/1512.03385)

## Reproduction

The three runs are available from the dedicated research Snakefile. Run from the repository root in the project environment. The scheduler entry point accepts an optional LM_DEVICE for small CPU runs. Per-seed outputs go to data/generated/lm_scaling/residual/.

```bash
uv run snakemake -s research/lm-scaling/Snakefile -j1 data/generated/lm_scaling/residual/{1,2,3}.json
```

## Result

The three matched pairs completed on whartonstat CPU cores (Slurm 177949). The 99,584-parameter residual model had lower test loss in all three pairs after 400 updates. Mean test bits per byte fell from 2.972 to 2.813, with paired improvements of 0.171, 0.153 and 0.154. A positive identity-matching penalty explained at most 0.071% of the held-out squared gradient difference. Two of the three unconstrained fits gave negative coefficients. The shortcut has a measurable effect at this training budget. A simple preference for copying the input fails to explain that effect in this test. Separating easier optimization from implicit regularization requires comparisons at matched training loss and an explicit replacement that reproduces the training effect. [Per-seed measurements](paired-results.csv)

# Language-model pilot results

WikiText-2 raw, 32 validation articles for the perturbation and 32 independent test articles for next-token performance. Each article supplies 64 Unicode characters of context and 128 scored characters. All rates are per original UTF-8 byte, using the total number of bytes as the denominator. Lower clean bits per byte (BPB) means better prediction.

## LSTM intervention

Means across three matched seeds after 800 updates (1,228,800 byte targets per run). D is the finite dropout penalty on validation, in bits per byte.

| Width | Parameters | Clean test BPB | Dropout test BPB | Explicit test BPB | Clean D | Dropout D | Explicit D |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 66,304 | 3.1740 | 3.2115 | 3.1968 | 0.2102 | 0.0911 | 0.0926 |
| 192 | 395,008 | 2.8254 | 2.8471 | 2.8219 | 0.1844 | 0.0830 | 0.0831 |
| 512 | 2,363,648 | 2.5440 | 2.5520 | 2.5187 | 0.1583 | 0.0787 | 0.0791 |

### Paired held-out performance effects

Individual seed contrasts, in test BPB. A positive number means poorer prediction than the matched clean model.

| Width | Dropout − clean (seeds 1, 2, 3) | Explicit − clean (seeds 1, 2, 3) |
|---:|---|---|
| 64 | +0.0281, +0.0422, +0.0422 | +0.0216, +0.0203, +0.0265 |
| 192 | +0.0274, +0.0245, +0.0132 | -0.0035, +0.0050, -0.0120 |
| 512 | +0.0118, +0.0110, +0.0012 | -0.0257, -0.0175, -0.0329 |

### Mechanism recovery at moving checkpoints

For each dropout-trained model fit one coefficient on eight validation articles, then score gradients averaged over eight other articles. The scaling observable uses a further 32 validation articles. The target is the expected change in the training-objective gradient at fixed weights. R² and cosine columns are means across seeds. The coefficient column shows the range across seeds. Fixed-coefficient R² uses the theoretical coefficient of one.

| Step | Width | Fitted coefficient range | Held-out Fisher R² | Fixed-coefficient R² | Held-out ridge R² | Mask-replicate cosine |
|---:|---:|---|---:|---:|---:|---:|
| 200 | 64 | 1.000–1.029 | 0.98182 | 0.98195 | 0.00054 | 0.98425 |
| 200 | 192 | 0.985–0.995 | 0.95180 | 0.95182 | 0.00017 | 0.95257 |
| 200 | 512 | 0.985–1.003 | 0.92375 | 0.92391 | 0.00005 | 0.92271 |
| 800 | 64 | 0.986–1.022 | 0.97022 | 0.97053 | 0.00061 | 0.97587 |
| 800 | 192 | 1.004–1.029 | 0.95153 | 0.95162 | 0.00017 | 0.95389 |
| 800 | 512 | 0.968–1.014 | 0.93208 | 0.93133 | 0.00004 | 0.93285 |

### Training age and the sensitivity–performance relationship

The same dropout-trained models are observed twice. Means across three seeds, on identical evaluation articles at both checkpoints.

| Width | Validation D, step 200 | Validation D, step 800 | Test BPB, step 200 | Test BPB, step 800 |
|---:|---:|---:|---:|---:|
| 64 | 0.0611 | 0.0911 | 3.6318 | 3.2115 |
| 192 | 0.0510 | 0.0830 | 3.2193 | 2.8471 |
| 512 | 0.0455 | 0.0787 | 2.9019 | 2.5520 |

## Exploratory mask-noise ablation

Nine additional models used 16 independent output masks per minibatch. Each contrast pairs size, seed, initialization, data and update count. Positive single-mask minus 16-mask test BPB means worse independent test performance with a single mask. D is validation sensitivity measured with the same evaluation protocol in all arms.

| Width | 16-mask test BPB | 16-mask D | Single-mask − 16-mask test BPB (seeds 1, 2, 3) | Single-mask − explicit test BPB (mean) |
|---:|---:|---:|---|---:|
| 64 | 3.1961 | 0.0915 | +0.0088, +0.0218, +0.0156 | +0.0147 |
| 192 | 2.8223 | 0.0826 | +0.0321, +0.0218, +0.0206 | +0.0252 |
| 512 | 2.5238 | 0.0786 | +0.0371, +0.0211, +0.0264 | +0.0334 |

## Frozen pretrained checkpoints

Each model was evaluated in float32 with eight readout masks per validation position at dropout probability 0.2. F is the analytic second-order penalty. Entropy is the clean predictive entropy on validation, expressed in bits per byte of the observed continuation. Scores use the provider tokenizer with a fixed context/continuation boundary.

| Checkpoint | Unique parameters | Validation D | Validation F | Validation entropy | Clean test BPB |
|---|---:|---:|---:|---:|---:|
| pythia-1b | 1,011,781,632 | 0.12958 | 0.12730 | 1.12232 | 1.36596 |
| pythia-2.8b | 2,775,208,960 | 0.11213 | 0.11107 | 1.04680 | 1.27341 |
| qwen-0.5b | 494,032,768 | 0.53330 | 0.50700 | 1.12751 | 1.38764 |
| qwen-1.5b | 1,543,714,304 | 0.35653 | 0.34326 | 1.00242 | 1.20702 |

### Larger minus smaller model

Percentile 95% intervals use 10,000 paired resamples of the same 32 articles, conditional on the measured checkpoints and mask draws. They quantify uncertainty over evaluation articles, leaving training-seed and provider uncertainty open.

| Family | Validation ΔD [95% interval] | Test ΔBPB [95% interval] |
|---|---:|---:|
| pythia | -0.01745 [-0.02070, -0.01436] | -0.09255 [-0.12471, -0.06182] |
| qwen | -0.17677 [-0.20518, -0.14774] | -0.18062 [-0.22148, -0.14126] |

The compressed measurement archive includes per-article sufficient statistics, excerpt hashes, both RNN checkpoints, target and residual gradient norms, and all snapshot revisions. The companion progress log interprets the decision rules.

## Four-size replication on fresh articles

All eight base checkpoints were evaluated on WikiText-2 train articles reserved for this replication. The first 64 articles measure D, and a disjoint 64 measure clean BPB. These articles may overlap provider pretraining. F denotes the analytic prediction for D.

| Checkpoint | Unique parameters | D | F | Predictive entropy | Clean BPB |
|---|---:|---:|---:|---:|---:|
| pythia-160m | 162,322,944 | 2.09586 | 1.86127 | 1.48942 | 1.58044 |
| pythia-410m | 405,334,016 | 0.18862 | 0.18534 | 1.28303 | 1.43110 |
| pythia-1b | 1,011,781,632 | 0.13606 | 0.13454 | 1.20316 | 1.35316 |
| pythia-2.8b | 2,775,208,960 | 0.11796 | 0.11769 | 1.12172 | 1.26632 |
| qwen-0.5b | 494,032,768 | 0.56814 | 0.51344 | 1.21220 | 1.33826 |
| qwen-1.5b | 1,543,714,304 | 0.35511 | 0.33836 | 1.04218 | 1.22396 |
| qwen-3b | 3,085,938,688 | 0.31076 | 0.29233 | 0.98477 | 1.19760 |
| qwen-7b | 7,615,616,512 | 0.59274 | 0.42579 | 0.92544 | 1.13113 |

### Adjacent size comparisons

Differences are larger minus smaller. The six D intervals use 100,000 paired article resamples with a two-sided Bonferroni correction for a nominal 95% simultaneous coverage. These percentile bootstrap intervals approximate evaluation-text uncertainty conditional on the selected checkpoints and mask draws. BPB differences are descriptive.

| Smaller → larger | ΔD | Simultaneous interval | Δ clean BPB |
|---|---:|---:|---:|
| pythia-160m → pythia-410m | -1.90725 | [-2.00298, -1.81667] | -0.14934 |
| pythia-410m → pythia-1b | -0.05256 | [-0.05719, -0.04805] | -0.07794 |
| pythia-1b → pythia-2.8b | -0.01810 | [-0.02174, -0.01471] | -0.08684 |
| qwen-0.5b → qwen-1.5b | -0.21303 | [-0.24376, -0.18356] | -0.11430 |
| qwen-1.5b → qwen-3b | -0.04435 | [-0.05712, -0.03156] | -0.02637 |
| qwen-3b → qwen-7b | +0.28198 | [+0.24637, +0.31880] | -0.06647 |

Across providers, lower D accompanies lower independent BPB in 5 of 16 Pythia–Qwen comparisons. These comparisons share checkpoints and evaluation text.

## Held-out coordinate protection

The calibration panel selects the readout coordinate with the largest summed second-order contribution. On 64 separate articles we repeat the finite-mask measurement with that coordinate always at its clean value. A seeded random other coordinate controls for protecting any coordinate. Identical random masks pair the three interventions within each model.

| Checkpoint | Selected coordinate (zero-based) | Share of analytic penalty | D, all eligible | D, top protected | D, random protected | Held-out D removed by protecting top |
|---|---:|---:|---:|---:|---:|---:|
| pythia-160m | 515 of 768 | 0.2% | 2.06659 | 2.06211 | 2.06438 | 0.2% |
| pythia-410m | 719 of 1024 | 1.6% | 0.18972 | 0.18660 | 0.18958 | 1.6% |
| qwen-3b | 1979 of 2048 | 23.1% | 0.31004 | 0.24546 | 0.30970 | 20.8% |
| qwen-7b | 879 of 3584 | 23.2% | 0.56881 | 0.45951 | 0.56878 | 19.2% |

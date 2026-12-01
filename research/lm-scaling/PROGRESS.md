# Experiment log

## 2026-12-01 • design checkpoint

Read the manuscript conclusions, scaling and normalization appendices. Located the historical code and three types of outputs and independently recomputed projection fits from saved JSON statistics. The negative ridge result and the options considered are recorded in [the audit](AUDIT.md) and [the design](PLAN.md). The new branch starts at parent revision `210bcc4`. Initial decision recorded before training or scoring the new candidates.

## 2026-12-01 • controlled training

All 27 LSTM arms completed under Slurm array 177810. The same initialized model and ordered minibatches were paired across arms within each size and seed. The ordinary training arm beat stochastic dropout on the independent test sample for all nine pairs. At step 800, the Fisher candidate scored held-out R² of 0.929–0.977 across dropout-trained LSTMs. Fitted coefficients ranged from 0.968 to 1.029. Ridge R² stayed below 0.001. Independent mask-replicate gradient cosines ranged from 0.928 to 0.978. A three-coordinate double-precision positive control enumerated every mask and verified the expected cross-entropy/KL identity, its gradient, and the analytic quadratic prediction. Slurm job 177809 is evaluating the frozen checkpoints.

## 2026-12-01 • follow-up design before mask-averaged training

The deterministic penalty closely matched stochastic dropout's validation sensitivity, yet clean test losses differed, especially at width 512. Before running a fourth arm, specify a 16-mask gradient average with the same examples, optimizer, step count and probability. Conditional on model and data this preserves the expected loss gradient and divides the mask-induced gradient covariance by 16. Adam's nonlinear moments can transmit this change to the training path. The primary follow-up contrast is single-mask minus 16-mask test BPB at step 800 within each size and seed. Compare its sign with single-mask minus explicit BPB. Compare validation D as a secondary readout. This is an exploratory test selected after observing the original LSTM arms. It does not estimate the infinite-mask limit or remove minibatch sampling.

## 2026-12-01 • mask-noise result and training-age check

All nine follow-up runs completed (Slurm array 177824). Averaging 16 masks improved test BPB relative to the corresponding single-mask run in nine of nine pairs. The mean improvements were 0.0154, 0.0248 and 0.0282 bits/byte for widths 64, 192 and 512. The explicit penalty arm tracked the 16-mask performance more closely than the single-mask arm at each width on average. Identical data, initialization, expected masked objective and optimizer hyperparameters make this a controlled effect of changing mask sampling in this training regime. The sign can still depend on training duration, data reuse and optimizer.

Training age changes the interpretation of the sensitivity–performance association. For dropout-trained models at step 800, both D and test BPB fall as width grows. At a fixed width, training from step 200 to step 800 raises D and improves test BPB in every seed. A single monotone map from D to performance across sizes and ages would have to explain these opposite directions. Retain both axes in any model of generalization.

# Experiment log

## 2026-12-01 • design checkpoint

Read the manuscript conclusions, scaling and normalization appendices. Located the historical code and three types of outputs and independently recomputed projection fits from saved JSON statistics. The negative ridge result and the options considered are recorded in [the audit](AUDIT.md) and [the design](PLAN.md). The new branch starts at parent revision `210bcc4`. Initial decision recorded before training or scoring the new candidates.

## 2026-12-01 • controlled training

All 27 LSTM arms completed under Slurm array 177810. The same initialized model and ordered minibatches were paired across arms within each size and seed. The ordinary training arm beat stochastic dropout on the independent test sample for all nine pairs. At step 800, the Fisher candidate scored held-out R² of 0.929–0.977 across dropout-trained LSTMs. Fitted coefficients ranged from 0.968 to 1.029. Ridge R² stayed below 0.001. Independent mask-replicate gradient cosines ranged from 0.928 to 0.978. A three-coordinate double-precision positive control enumerated every mask and verified the expected cross-entropy/KL identity, its gradient, and the analytic quadratic prediction. Slurm job 177809 is evaluating the frozen checkpoints.

## 2026-12-01 • follow-up design before mask-averaged training

The deterministic penalty closely matched stochastic dropout's validation sensitivity, yet clean test losses differed, especially at width 512. Before running a fourth arm, specify a 16-mask gradient average with the same examples, optimizer, step count and probability. Conditional on model and data this preserves the expected loss gradient and divides the mask-induced gradient covariance by 16. Adam's nonlinear moments can transmit this change to the training path. The primary follow-up contrast is single-mask minus 16-mask test BPB at step 800 within each size and seed. Compare its sign with single-mask minus explicit BPB. Compare validation D as a secondary readout. This is an exploratory test selected after observing the original LSTM arms. It does not estimate the infinite-mask limit or remove minibatch sampling.

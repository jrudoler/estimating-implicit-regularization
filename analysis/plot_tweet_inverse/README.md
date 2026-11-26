# Inverse regularization animation

Build with `.venv/bin/snakemake --snakefile workflow/Snakefile --cores 1 results/figures/tweet_inverse.gif`.
The rule runs locally, including with the SLURM profile.

This self-contained illustration uses empirical loss `L(theta) = (theta - 2)^2 / 2`
and penalty `R(theta) = lambda * theta^2`. It holds the observed weight at 0.8
and adjusts lambda from 0.15 to 0.75, where the gradients cancel. The GIF loops
over an eight-second fit with pauses at the initial and final strengths.

Dependencies: Matplotlib, NumPy, and Pillow from the project environment.

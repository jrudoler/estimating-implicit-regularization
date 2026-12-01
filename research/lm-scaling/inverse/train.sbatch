#!/bin/bash
#SBATCH --partition=whartonstat
#SBATCH --job-name=lm_clean_endpoint
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=00:30:00
#SBATCH --array=0-11%6
#SBATCH --output=logs/slurm/%x-%A-%a.log
#SBATCH --error=logs/slurm/%x-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the research checkout}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
arms=(high explicit low zero)
index="${SLURM_ARRAY_TASK_ID:?}"
"${LM_PYTHON:-$PWD/.venv/bin/python}" research/lm-scaling/inverse_endpoint.py \
    --seed "$((index/4+1))" --arm "${arms[index%4]}" --device "${LM_DEVICE:-cpu}" "$@"

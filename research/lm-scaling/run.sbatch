#!/bin/bash
#SBATCH --partition=whartonstat
#SBATCH --job-name=lm_readout
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x-%j.log
#SBATCH --error=logs/slurm/%x-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the research checkout root}"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
python_bin="${LM_PYTHON:-$PWD/.venv/bin/python}"
case "${1:?Expected pretrained, ladder, rnn or averaged}" in
    pretrained)
        for model in pythia-1b pythia-2.8b qwen-0.5b qwen-1.5b; do
            f="data/generated/lm_scaling/pretrained/$model.json"
            if [[ ! -f "$f" ]]; then
                "$python_bin" research/lm-scaling/pretrained.py --model "$model" --output "$f"
            fi
        done
        ;;
    ladder)
        # Start the largest snapshots first to overlap shared-storage reads.
        models=(qwen-7b qwen-3b pythia-2.8b pythia-1b qwen-1.5b qwen-0.5b pythia-410m pythia-160m)
        model="${models[${SLURM_ARRAY_TASK_ID:?Submit as an array}]}"
        f="data/generated/lm_scaling/ladder/$model.json"
        if [[ ! -f "$f" ]]; then
            "$python_bin" research/lm-scaling/pretrained.py --panel ladder --model "$model" --output "$f"
        fi
        ;;
    channels)
        models=(qwen-7b qwen-3b pythia-410m pythia-160m)
        model="${models[${SLURM_ARRAY_TASK_ID:?Submit as an array}]}"
        f="data/generated/lm_scaling/channels/$model.json"
        if [[ ! -f "$f" ]]; then
            "$python_bin" research/lm-scaling/channels.py --model "$model" --output "$f"
        fi
        ;;
    residual-endpoint)
        export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
        "$python_bin" research/lm-scaling/residual_endpoint.py --seed "${SLURM_ARRAY_TASK_ID:?Submit seeds as array indices}" --device "${LM_DEVICE:-cuda}"
        ;;
    residual-candidates)
        export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
        "$python_bin" research/lm-scaling/residual_candidates.py --seed "${SLURM_ARRAY_TASK_ID:?Submit seeds as array indices}" --device "${LM_DEVICE:-cuda}" "${@:2}"
        ;;
    residual)
        seed="${SLURM_ARRAY_TASK_ID:?Submit seeds as array indices}"
        f="data/generated/lm_scaling/residual/$seed.json"
        "$python_bin" research/lm-scaling/residual_pilot.py --seed "$seed" --device "${LM_DEVICE:-cuda}" --output "$f"
        ;;
    rnn|averaged)
        if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
            widths=(64 192 512)
            width="${widths[$((SLURM_ARRAY_TASK_ID % 3))]}"
            seed=$((1 + SLURM_ARRAY_TASK_ID / 3))
        else
            width="${2:?Expected width}"
            seed="${3:?Expected seed}"
        fi
        arms=(clean dropout explicit)
        if [[ "$1" == averaged ]]; then arms=(averaged); fi
        for arm in "${arms[@]}"; do
            f="data/generated/lm_scaling/rnn/$width-$seed-$arm.json"
            if [[ ! -f "$f" ]]; then
                "$python_bin" research/lm-scaling/rnn.py --width "$width" --seed "$seed" --arm "$arm" --output "$f"
            fi
        done
        ;;
    *) exit 2 ;;
esac

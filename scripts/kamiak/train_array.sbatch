#!/bin/bash
# One GPU job per line of a run list (configs/deep_runs.txt or configs/lr_sweep.txt).
#
#   sbatch --array=1-7  scripts/kamiak/train_array.sbatch configs/deep_runs.txt    # phase 1
#   sbatch --array=8-21 scripts/kamiak/train_array.sbatch configs/deep_runs.txt    # phase 2
#   sbatch --array=1-10 scripts/kamiak/train_array.sbatch configs/lr_sweep.txt
#
# Array index N = N-th non-comment line. Check the partition / module names for your Kamiak account
# (`sinfo`, `module avail`) and edit the TODO lines below.
#SBATCH --job-name=galaxy10
#SBATCH --partition=kamiak            # TODO: a GPU partition you can use (e.g. your lab's or the backfill queue)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
# TODO: load your Python / CUDA modules or activate the environment created by setup_env.sh
# module load python3 cuda
source .venv-models/bin/activate

RUNLIST="${1:-configs/deep_runs.txt}"
LINE=$(grep -v '^\s*#' "$RUNLIST" | grep -v '^\s*$' | sed -n "${SLURM_ARRAY_TASK_ID}p")
read -r MODEL SEED EXTRA <<< "$LINE"
echo "run: model=$MODEL seed=$SEED extra=${EXTRA:-}"
export HF_HUB_OFFLINE=1   # weights were cached on the login node by download_weights.py
python train_deep.py --model "$MODEL" --seed "$SEED" --workers 6 ${EXTRA:-}

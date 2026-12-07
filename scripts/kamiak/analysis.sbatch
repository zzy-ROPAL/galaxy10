#!/bin/bash
# After training: occlusion test, attention distance and the summary tables/figures.
#   sbatch scripts/kamiak/analysis.sbatch
#SBATCH --job-name=galaxy10-analysis
#SBATCH --partition=kamiak            # TODO: GPU partition
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv-models/bin/activate
python eval_occlusion.py results/deep/{resnet50,vit_s16,convnext_t,swin_t,vit_s16_avg,vit_s16_local3}/seed* --split test
python attention_distance.py results/deep/{vit_s16,vit_s16_avg,vit_s16_local3}/seed* --split test
python summarize_results.py

#!/bin/bash
# Run ONCE on a Kamiak login node (it has internet; compute nodes may not).
set -euo pipefail
python3 -m venv .venv-models
source .venv-models/bin/activate
pip install --upgrade pip
# Pick the torch build that matches the cluster's CUDA driver; see https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-models.txt
python download_weights.py          # caches the ImageNet-1k checkpoints in ~/.cache/huggingface

#!/bin/bash
# Follow-up experiments: 14 GPU runs from configs/extra_runs.txt, then analyze_extra.py and the summary.
#   nohup bash scripts/run_extra.sh > logs/extra.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
bash scripts/run_gpu_phase.sh 1 14 configs/extra_runs.txt
.venv-models/bin/python analyze_extra.py
.venv-models/bin/python summarize_results.py
echo "extra experiments done: see results/summary/extra/"

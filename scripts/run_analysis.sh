#!/bin/bash
# H1 ablation analysis + report tables, over whichever runs already exist.
#
#   bash scripts/run_analysis.sh seed0       # phase 1: seed 0 only
#   bash scripts/run_analysis.sh 'seed*'     # after all 21 runs: every seed
#
# Step 1 (ablation E) hides the image periphery and re-scores each trained model.
# Step 2 (ablation F) measures mean attention distance per layer/class for the ViTs.
# Step 3 collects every run into results/summary/ (tables, H1 tests, figures).
#
# A failing step is reported but does not stop the later ones: the summary is still
# worth producing when one ablation is unavailable. Exits non-zero if anything failed.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="$PWD/.venv-models/bin/python"
SEED_GLOB="${1:-seed0}"
SPLIT="${2:-test}"
TAG=$(echo "$SEED_GLOB" | tr -d "*'\"")
LOG="logs/analysis_${TAG}.log"
mkdir -p logs results

# eval_occlusion covers the pretrained + ablation models (the scratch CNN is not part of H1);
# attention distance only applies to the ViTs.
OCC_MODELS=(resnet50 vit_s16 convnext_t swin_t vit_s16_avg vit_s16_local3)
ATT_MODELS=(vit_s16 vit_s16_avg vit_s16_local3)

collect() {           # $@ = model names -> prints existing run dirs matching $SEED_GLOB
    local m d
    for m in "$@"; do
        for d in results/deep/"$m"/$SEED_GLOB; do
            [ -f "$d/run.json" ] && [ -f "$d/checkpoint.pt" ] && echo "$d"
        done
    done
}

mapfile -t OCC_DIRS < <(collect "${OCC_MODELS[@]}")
mapfile -t ATT_DIRS < <(collect "${ATT_MODELS[@]}")

{
echo "=== analysis start $(date -u +%Y-%m-%dT%H:%M:%SZ) | seeds=$SEED_GLOB split=$SPLIT ==="
echo "occlusion runs      (${#OCC_DIRS[@]}): ${OCC_DIRS[*]:-none}"
echo "attention runs      (${#ATT_DIRS[@]}): ${ATT_DIRS[*]:-none}"
} | tee -a "$LOG"

rc_total=0

echo | tee -a "$LOG"
echo "--- 1/3 eval_occlusion.py (H1 ablation E) ---" | tee -a "$LOG"
if (( ${#OCC_DIRS[@]} > 0 )); then
    "$PY" eval_occlusion.py "${OCC_DIRS[@]}" --split "$SPLIT" --workers 4 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
    (( rc != 0 )) && { echo "!!! eval_occlusion.py FAILED rc=$rc" | tee -a "$LOG"; rc_total=1; }
else
    echo "no runs matched; skipping" | tee -a "$LOG"; rc_total=1
fi

echo | tee -a "$LOG"
echo "--- 2/3 attention_distance.py (H1 ablation F) ---" | tee -a "$LOG"
if (( ${#ATT_DIRS[@]} > 0 )); then
    "$PY" attention_distance.py "${ATT_DIRS[@]}" --split "$SPLIT" 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
    (( rc != 0 )) && { echo "!!! attention_distance.py FAILED rc=$rc" | tee -a "$LOG"; rc_total=1; }
else
    echo "no runs matched; skipping" | tee -a "$LOG"; rc_total=1
fi

echo | tee -a "$LOG"
echo "--- 3/3 summarize_results.py ---" | tee -a "$LOG"
"$PY" summarize_results.py 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
(( rc != 0 )) && { echo "!!! summarize_results.py FAILED rc=$rc" | tee -a "$LOG"; rc_total=1; }

echo | tee -a "$LOG"
echo "=== analysis finished $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc_total ===" | tee -a "$LOG"
exit $rc_total

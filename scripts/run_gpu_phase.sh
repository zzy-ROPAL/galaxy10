#!/bin/bash
# GPU track: run a range of a run list SEQUENTIALLY, in the file's order (one GPU, one run at a time).
#
# Line numbers count NON-COMMENT, non-blank lines, exactly like scripts/kamiak/train_array.sbatch,
# so "lines 1-21" of configs/deep_runs.txt = 7 models x seeds 0,1,2 and all seed-0 runs finish first.
#
#   nohup bash scripts/run_gpu_phase.sh 1 21 > logs/gpu_phase.log 2>&1 &   # full phase
#   nohup bash scripts/run_gpu_phase.sh 3 3  > logs/gpu_rerun3.log  2>&1 &  # rerun only line 3
#
# A failing run does NOT abort the phase: it is logged, added to the failure summary, and the next
# run starts. Rerun individual failures with the single-line form above after fixing the cause.
# Per-run stdout goes to logs/deep_<model>_seed<seed>.log; progress to logs/gpu_phase_status.tsv.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="$ROOT/.venv-models/bin/python"
FROM="${1:-1}"
TO="${2:-21}"
RUNLIST="${3:-configs/deep_runs.txt}"
WORKERS="${WORKERS:-6}"          # dataloader workers; leaves cores for the parallel CPU phase
STATUS="$ROOT/logs/gpu_phase_status.tsv"
mkdir -p logs results
export HF_HUB_OFFLINE=1          # checkpoints were cached by download_weights.py

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

[ -x "$PY" ] || { echo "missing $PY" >&2; exit 1; }
[ -f "$RUNLIST" ] || { echo "missing run list $RUNLIST" >&2; exit 1; }

mapfile -t LINES < <(grep -v '^[[:space:]]*#' "$RUNLIST" | grep -v '^[[:space:]]*$')
COUNT=${#LINES[@]}
(( TO > COUNT )) && { echo "note: clamping TO=$TO to $COUNT (run list has $COUNT runs)"; TO=$COUNT; }
(( FROM >= 1 )) || { echo "FROM must be >= 1" >&2; exit 1; }
(( FROM <= TO )) || { echo "empty range $FROM-$TO" >&2; exit 1; }

echo "=== GPU phase start $(stamp) ==="
echo "run list : $RUNLIST ($COUNT runs)"
echo "range    : lines $FROM-$TO"
echo "workers  : $WORKERS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo

failed=()
for ((i = FROM; i <= TO; i++)); do
    read -r MODEL SEED EXTRA <<< "${LINES[$((i - 1))]}"
    # Tagged runs (the LR sweep, the ep30 pair) share model+seed with the main runs, so the tag
    # has to be part of the log name or they overwrite each other and the untagged run's log.
    # Mirrors the run directory train_deep.py builds: <model>[_<tag>]/seed<seed>.
    TAG=$(sed -n 's/.*--tag[[:space:]]\+\([A-Za-z0-9._-]\+\).*/\1/p' <<< "${EXTRA:-}")
    log="logs/deep_${MODEL}${TAG:+_$TAG}_seed${SEED}.log"
    echo "--- [$i/$TO] model=$MODEL seed=$SEED extra=${EXTRA:-none} -> $log  $(stamp) ---"
    printf '%s\t%s\t%s\t%s\tstart\n' "$(stamp)" "$i" "$MODEL" "$SEED" >> "$STATUS"

    "$PY" train_deep.py --model "$MODEL" --seed "$SEED" --workers "$WORKERS" ${EXTRA:-} > "$log" 2>&1
    rc=$?

    printf '%s\t%s\t%s\t%s\texit=%s\n' "$(stamp)" "$i" "$MODEL" "$SEED" "$rc" >> "$STATUS"
    if (( rc != 0 )); then
        echo "!!! FAILED line $i ($MODEL seed$SEED, rc=$rc) - see $log - continuing with the next run"
        echo "    last log lines:"
        tail -5 "$log" | sed 's/^/      /'
        failed+=("line $i: $MODEL seed$SEED rc=$rc")
    else
        echo "    ok: $(tail -1 "$log")"
    fi
done

echo
echo "=== GPU phase finished $(stamp) (lines $FROM-$TO) ==="
if (( ${#failed[@]} > 0 )); then
    echo "FAILED RUNS (${#failed[@]}):"
    printf '  %s\n' "${failed[@]}"
    exit 1
fi
echo "all $((TO - FROM + 1)) runs in lines $FROM-$TO succeeded"

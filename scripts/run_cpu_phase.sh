#!/bin/bash
# CPU track, run in parallel with the GPU phase: handcrafted features, then the five classical models.
#
#   nohup bash scripts/run_cpu_phase.sh > logs/cpu_phase.log 2>&1 &
#
# build_features.py reads the HDF5 directly (read-only), so it does not conflict with the image
# cache the GPU phase builds from the same file. Progress goes to logs/cpu_phase_status.tsv.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="$ROOT/.venv-models/bin/python"
NJOBS="${NJOBS:-4}"
STATUS="$ROOT/logs/cpu_phase_status.tsv"
mkdir -p logs results

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
record() { printf '%s\t%s\t%s\n' "$(stamp)" "$1" "$2" >> "$STATUS"; }

[ -x "$PY" ] || { echo "missing $PY" >&2; exit 1; }

echo "=== CPU phase start $(stamp) ==="
record cpu_phase start

echo
echo "--- 1/2 build_features.py -> logs/build_features.log ---"
if [ -f data/processed/features_v1/raw_features.npz ]; then
    echo "raw_features.npz already exists; skipping extraction"
    record build_features skipped
else
    "$PY" build_features.py > logs/build_features.log 2>&1
    rc=$?
    record build_features "exit=$rc"
    if (( rc != 0 )); then
        echo "!!! build_features.py FAILED (rc=$rc) - see logs/build_features.log"
        tail -20 logs/build_features.log | sed 's/^/      /'
        echo "=== CPU phase aborted $(stamp) (classical models need the features) ==="
        record cpu_phase "aborted rc=$rc"
        exit $rc
    fi
    echo "    features built $(stamp)"
fi

echo
echo "--- 2/2 train_classical.py --n-jobs $NJOBS -> logs/train_classical.log ---"
"$PY" train_classical.py --n-jobs "$NJOBS" > logs/train_classical.log 2>&1
rc=$?
record train_classical "exit=$rc"
if (( rc != 0 )); then
    echo "!!! train_classical.py FAILED (rc=$rc) - see logs/train_classical.log"
    tail -20 logs/train_classical.log | sed 's/^/      /'
    record cpu_phase "aborted rc=$rc"
    exit $rc
fi
grep -h "^\[" logs/train_classical.log | sed 's/^/    /' || true

echo
echo "=== CPU phase done $(stamp) ==="
record cpu_phase done

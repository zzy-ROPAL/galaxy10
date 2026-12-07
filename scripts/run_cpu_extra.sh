#!/bin/bash
# CPU follow-ups, run in parallel with the GPU phases:
#   1. imbalance ablation: every classical model without class balancing
#   2. extended grids for the two models whose winner sat on a grid edge (svm gamma, logreg C),
#      written to results/classical_extended/ so the committed results/classical/ run is untouched
#
#   nohup bash scripts/run_cpu_extra.sh > logs/cpu_extra.log 2>&1 &
#
# Both steps select hyperparameters by 5-fold CV on the training partition only.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="$PWD/.venv-models/bin/python"
NJOBS="${NJOBS:-4}"
STATUS="$PWD/logs/cpu_extra_status.tsv"
mkdir -p logs results

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
record() { printf '%s\t%s\t%s\n' "$(stamp)" "$1" "$2" >> "$STATUS"; }

[ -x "$PY" ] || { echo "missing $PY" >&2; exit 1; }
rc_total=0

echo "=== CPU extra phase start $(stamp) ==="
record cpu_extra start

echo
echo "--- 1/2 train_classical.py --unweighted  -> logs/train_classical_unweighted.log ---"
"$PY" train_classical.py --unweighted --n-jobs "$NJOBS" > logs/train_classical_unweighted.log 2>&1
rc=$?
record train_classical_unweighted "exit=$rc"
if (( rc != 0 )); then
    echo "!!! FAILED rc=$rc"; tail -20 logs/train_classical_unweighted.log | sed 's/^/      /'; rc_total=1
else
    grep -h "^\[" logs/train_classical_unweighted.log | sed 's/^/    /'
fi

echo
echo "--- 2/2 train_classical.py --models svm logreg --grid extended -> results/classical_extended/ ---"
"$PY" train_classical.py --models svm logreg --grid extended --n-jobs "$NJOBS" \
      --out results/classical_extended > logs/train_classical_extended.log 2>&1
rc=$?
record train_classical_extended "exit=$rc"
if (( rc != 0 )); then
    echo "!!! FAILED rc=$rc"; tail -20 logs/train_classical_extended.log | sed 's/^/      /'; rc_total=1
else
    grep -h "^\[" logs/train_classical_extended.log | sed 's/^/    /'
fi

echo
echo "=== CPU extra phase finished $(stamp) rc=$rc_total ==="
record cpu_extra "done rc=$rc_total"
exit $rc_total

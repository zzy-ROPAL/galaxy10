#!/bin/bash
# One-shot environment setup and pre-flight checks for the local GPU workstation.
# torch / torchvision (CUDA build) are expected to be installed already; this adds the
# remaining model dependencies and verifies everything needed by the two run phases.
#
#   bash scripts/setup_and_check.sh
#
# Exits non-zero on the first real problem, so the training phases are never started
# against a broken environment.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="$ROOT/.venv-models/bin/python"
PIP="$ROOT/.venv-models/bin/pip"
mkdir -p logs

fail() { echo "FAILED: $*" >&2; exit 1; }

[ -x "$PY" ] || fail ".venv-models is missing; create it with: python3 -m venv .venv-models"

echo "=== 1/5 install requirements-models.txt ==="
"$PIP" install -r requirements-models.txt 2>&1 | tail -5 || fail "pip install"

echo
echo "=== 2/5 verify CUDA ==="
"$PY" - <<'EOF' || exit 1
import sys, torch
print("torch", torch.__version__, "| cuda build", torch.version.cuda)
if not torch.cuda.is_available():
    sys.exit("torch.cuda.is_available() is False")
print("device:", torch.cuda.get_device_name(0),
      "| sm_%d%d" % torch.cuda.get_device_capability(0),
      "| bf16", torch.cuda.is_bf16_supported())
x = torch.randn(4096, 4096, device="cuda")
assert torch.isfinite(x @ x).all()
print("cuda matmul ok")
EOF

echo
echo "=== 3/5 verify the raw data checksum ==="
EXPECTED=a920094d5e470e3705f4691c0d6dff54
ACTUAL=$(md5sum data/raw/Galaxy10_DECals_NoDuplicated.h5 | cut -d' ' -f1)
echo "expected $EXPECTED"
echo "actual   $ACTUAL"
[ "$ACTUAL" = "$EXPECTED" ] || fail "MD5 mismatch - do not train on this file"

echo
echo "=== 4/5 cache pretrained checkpoints ==="
"$PY" download_weights.py 2>&1 | tail -20 || fail "download_weights.py"

echo
echo "=== 5/5 unit tests ==="
"$PY" -m unittest discover -s tests 2>&1 | tail -20 || fail "unit tests"

echo
echo "=== pre-flight OK: both phases can be started ==="

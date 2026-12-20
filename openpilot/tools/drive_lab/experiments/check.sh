#!/bin/bash
set -euo pipefail
source experiments/environment.sh
bash check.sh
"$SP" -m pytest -q -c /dev/null --confcutdir="$MD_TOOLS" "$MD_TOOLS"
"$SP" -m unittest discover -s experiments/tests -p test_evaluation.py -q
"$SP" -m unittest discover -s experiments/tests -p test_qualification.py -q
"$PY" -m unittest discover -s experiments/tests -p test_motion.py -q
"$PY" -m unittest discover -s experiments/tests -p test_support.py -q
"$PY" -m unittest discover -s experiments/tests -p test_sweep.py -q
PYTHONPATH="$PWD/opendbc-forester:$PWD" "$FP" -B -m unittest discover -s experiments/tests -p test_passive.py -q
bash experiments/opendbc_checks.sh
if [ "${1:-}" = '--records' ]; then
  "$PY" -m experiments.receipts
  "$TP" -m experiments.verify_causal
fi

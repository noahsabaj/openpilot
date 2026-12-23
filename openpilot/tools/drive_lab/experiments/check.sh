#!/bin/bash
set -euo pipefail
source experiments/environment.sh
bash check.sh
"$SP" -m pytest -q -c /dev/null --confcutdir="$MD_TOOLS" "$MD_TOOLS"
"$SP" -m unittest discover -s experiments/tests -p test_evaluation.py -q
"$SP" -m unittest discover -s experiments/tests -p test_qualification.py -q
"$SP" -m unittest experiments.tests.test_crossings experiments.tests.test_lean experiments.tests.test_workers experiments.tests.test_memory experiments.tests.test_benchmark -q
"$PY" -m unittest discover -s experiments/tests -p test_motion.py -q
"$PY" -m unittest discover -s experiments/tests -p test_bev_study.py -q
"$PY" -m unittest discover -s experiments/tests -p test_support.py -q
"$PY" -m unittest discover -s experiments/tests -p test_sweep.py -q
"$PY" -m unittest discover -s experiments/tests -p test_versions.py -q
"$PY" -m unittest discover -s experiments/tests -p test_suite.py -q
"$TP" -m unittest discover -s experiments/tests -p test_shadow.py -q
PYTHONPATH="$PWD/opendbc-forester:$PWD" "$FP" -B -m unittest discover -s experiments/tests -p test_passive.py -q
bash experiments/opendbc_checks.sh
if [ "${1:-}" = '--records' ]; then
  "$PY" -m experiments.receipts
  "$TP" -m experiments.verify_causal
  "$PY" -m experiments.verify_reports
fi

#!/bin/bash
set -eu
source local_env.sh
export PYTHONPATH="$PWD/openpilot:$PWD/openpilot/msgq_repo:$PWD/openpilot/opendbc_repo"
"$PY" -m pytest -q -c /dev/null --rootdir="$PWD/openpilot" --confcutdir="$PWD/openpilot/openpilot/tools" "$TR" "$MV"

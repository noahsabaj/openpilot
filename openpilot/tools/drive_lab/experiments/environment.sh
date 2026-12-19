# Source from work/advance. The isolated opendbc interpreter is only used for passive logs.
source ./local_env.sh
export PYTHONPATH="$ADVANCE_ROOT:$ADVANCE_ROOT/openpilot:$ADVANCE_ROOT/openpilot/msgq_repo:$ADVANCE_ROOT/openpilot/opendbc_repo"
export SP="$ADVANCE_ROOT/sim/.venv/bin/python"
export FP="$ADVANCE_ROOT/opendbc-forester/.venv/bin/python"
export TP="$ADVANCE_ROOT/study/probe/.venv/bin/python"
export MD_TOOLS="$ADVANCE_ROOT/openpilot/openpilot/tools/e2e_sim"
export DL="$ADVANCE_ROOT/openpilot/openpilot/tools/drive_lab"
export OUT="$ADVANCE_ROOT/../../outputs/Drive-Lab"
export R="$OUT/results"
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
export PYTEST_ADDOPTS="-p no:cacheprovider"

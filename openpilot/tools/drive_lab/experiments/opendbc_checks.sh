#!/bin/bash
# Use a throwaway checkout so the host safety tests never leave build files in the fork.
set -euo pipefail
repo="$PWD/opendbc-forester"
python="$repo/.venv/bin/python"
scratch="$(mktemp -d "${TMPDIR:-/tmp}/drive-lab-checks.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
git -C "$repo" rev-parse HEAD
git -C "$repo" archive HEAD | tar -xf - -C "$scratch"
cd "$scratch"
export PYTHONPATH="$scratch"
"$python" -B -m unittest discover -s opendbc/car/subaru/tests -q
"$python" -B -m unittest discover -s opendbc/safety/tests -p 'test_subaru*.py' -q

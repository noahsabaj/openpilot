#!/bin/bash
# Run a simulation module on a Linux machine with an NVIDIA GPU, sharing one detector between all workers.
#   bash experiments/linux.sh experiments.benchmark run --jobs 12 --part 0 2
# Needs NVIDIA's OpenGL/EGL package (Ubuntu: libnvidia-gl-<driver>-server) and uv. The first run builds two
# environments and compiles the detector for this GPU, which takes a few minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD/openpilot"
export ADVANCE_ROOT="$PWD" PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MODELS="${MODELS:-$PWD/../../outputs/EyeSight-lab/models}"
export PYTHONPATH="$PWD:$root:$root/msgq_repo:$root/opendbc_repo"
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
# One job per machine. Overlapping jobs run out of GPU memory, which can damage images without an error.
exec 9> "$HOME/autopilot-sim.lock"
flock -n 9 || { echo 'waiting for another simulation job'; flock 9; }
# Each environment records the requirements it was built from, and is updated when they change.
tools="$root/openpilot/tools/drive_lab"
want=$(sha256sum < "$tools/sim-requirements.txt")
if [ "$(cat simenv/.ready 2>/dev/null)" != "$want" ]; then
  uv venv -q --allow-existing --python 3.12 simenv
  uv pip install -q --python simenv/bin/python -r "$tools/sim-requirements.txt"
  [ -f simenv/lib/python3.12/site-packages/metadrive/assets/version.txt ] || simenv/bin/python -m metadrive.pull_asset
  echo "$want" > simenv/.ready
fi
want=$(sha256sum < "$tools/detector-requirements.txt")
if [ "$(cat detenv/.ready 2>/dev/null)" != "$want" ]; then
  uv venv -q --allow-existing --python 3.12 detenv
  uv pip install -q --python detenv/bin/python -r "$tools/detector-requirements.txt"
  echo "$want" > detenv/.ready
fi
folder=$(mktemp -d)
export DETECTOR_SOCKET="$folder/detector.sock"
mkdir -p experiments/run/logs
log="experiments/run/logs/detector-$(date -u +%Y%m%dT%H%M%SZ).log"
# The detector must not outlive this script or keep its lock.
env -u PYTHONPATH setpriv --pdeathsig TERM detenv/bin/python experiments/detector_server.py view/detection/yolox_s.onnx "$DETECTOR_SOCKET" > "$log" 2>&1 9>&- &
server=$!
finish() {
  status=$?
  if [ $status -ne 0 ]; then
    echo "job failed. End of the detector log, $log:"
    tail -20 "$log"
  fi
  kill $server 2>/dev/null || true
  rm -rf "$folder"
}
trap finish EXIT
until grep -q 'detector ready' "$log"; do
  kill -0 $server 2>/dev/null || exit 1
  sleep 0.5
done
simenv/bin/python -m "$@"

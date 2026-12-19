#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec python3 -I -B launch.py --review

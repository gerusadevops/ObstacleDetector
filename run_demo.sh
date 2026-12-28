#!/bin/bash
# Local helper for this Mac: uses the Python 3.9 packages already installed in
# the workspace, so no new environment is needed.
set -euo pipefail

cd "$(dirname "$0")"
export YOLO_CONFIG_DIR="$PWD/.ultralytics"
export PYTHONPATH="$(cd ../../../../deepseek-harness/default-workspace/.py39-pkgs && pwd)${PYTHONPATH:+:$PYTHONPATH}"

exec /usr/bin/python3 detect.py "$@"

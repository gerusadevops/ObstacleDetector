#!/bin/bash
# Local helper for this Mac: reuse the workspace Python packages.
set -euo pipefail
cd "$(dirname "$0")"
export YOLO_CONFIG_DIR="$(cd .. && pwd)/.ultralytics"
export PYTHONPATH="$(cd ../../../../../deepseek-harness/default-workspace/.py39-pkgs && pwd)${PYTHONPATH:+:$PYTHONPATH}"
exec /usr/bin/python3 server.py "$@"

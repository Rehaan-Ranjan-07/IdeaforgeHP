#!/usr/bin/env bash
# Copy the shared pipeline code from ../shared into code/ (keeps code/run and code/preprocess unless shared provides them).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
rsync -a --exclude '.gitkeep' --exclude '__pycache__' "$HERE/../shared/" "$HERE/code/"

#!/usr/bin/env bash
# Copy the single-source pipeline code from ../shared into this folder's code/ (Jetson and GPU stay identical).
# Keeps code/run and code/preprocess unless ../shared provides them.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
rsync -a --exclude '.gitkeep' --exclude '__pycache__' "$HERE/../shared/" "$HERE/code/"

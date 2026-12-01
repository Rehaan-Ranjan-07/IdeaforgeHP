#!/usr/bin/env bash
# Thin wrapper around the organisers' kit (harness, freeze tool, base build)
# so local runs and the Jetson tests use the same commands.
#
#   scripts/kit.sh check-base        the loaded base image is the published one
#   scripts/kit.sh build-jetson      build docker/jetson (arm64) via the kit
#   scripts/kit.sh sample [N]        write synthetic sample data to sample/
#   scripts/kit.sh smoke  [args]     QEMU CPU smoke test on a PC (no GPU, no timing)
#   scripts/kit.sh eval   [args]     real run on a Jetson Orin NX (needs nvpmodel mode 2)
#   scripts/kit.sh freeze [args]     freeze code/ models/ preprocess/ + image into frozen/
#
# The kit is not part of this repo. KIT_DIR points at it (default: ../team_kit
# next to this repo). Extra args go to harness/evaluate.py or tools/freeze.py.
# Settings (env): IMAGE (default ideaforge-jetson:dev), DATASET (default
# sample/dataset), MAPDIR (default sample/map), TEAM (default 5624).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KIT="${KIT_DIR:-$REPO/../team_kit}"
IMAGE="${IMAGE:-ideaforge-jetson:dev}"
DATASET="${DATASET:-sample/dataset}"
MAPDIR="${MAPDIR:-sample/map}"
TEAM="${TEAM:-5624}"

[[ -f "$KIT/harness/evaluate.py" ]] || { echo "kit not found at $KIT (set KIT_DIR)" >&2; exit 1; }
cmd="${1:-}"; shift || true
cd "$REPO"

evaluate() {
    python3 "$KIT/harness/evaluate.py" --image "$IMAGE" --code code --models models \
        --map "$MAPDIR" --dataset "$DATASET" "$@"
}

case "$cmd" in
    check-base)  python3 "$KIT/tools/freeze.py" --check-base ;;
    build-jetson) (cd "$KIT" && bash base/build.sh starter-arm64 --context "$REPO/docker/jetson" --tag "$IMAGE") ;;
    sample)      python3 "$KIT/harness/make_sample_data.py" sample/ --images "${1:-3}" ;;
    smoke)       evaluate --platform linux/arm64 --cpu "$@" ;;
    eval)        evaluate "$@" ;;
    freeze)      python3 "$KIT/tools/freeze.py" "$REPO" --image "$IMAGE" --team "$TEAM" "$@" ;;
    *) sed -n '2,15p' "${BASH_SOURCE[0]}" >&2; exit 2 ;;
esac

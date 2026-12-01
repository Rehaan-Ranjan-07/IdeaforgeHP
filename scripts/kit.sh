#!/usr/bin/env bash
# Thin wrapper around the organisers' kit (harness, freeze tool, base build)
# so local runs and the Jetson tests use the same commands.
#
#   scripts/kit.sh load-base <tar>   verify the base tar against published.json, docker load, check-base
#   scripts/kit.sh check-base        the loaded base image is the published one
#   scripts/kit.sh build-jetson      build docker/jetson (arm64) via the kit
#   scripts/kit.sh sample [N]        write synthetic sample data to sample/
#   scripts/kit.sh smoke  [args]     QEMU CPU smoke test on a PC (no GPU, no timing)
#   scripts/kit.sh eval   [args]     real run on a Jetson Orin NX (needs nvpmodel mode 2)
#   scripts/kit.sh freeze [args]     freeze code/ models/ preprocess/ + image into frozen/
#
# The kit is vendored, unmodified, in organiser_kit/ (see its README_REPO.md).
# KIT_DIR overrides it; if organiser_kit/ is missing the sibling ../team_kit
# is used. Extra args go to harness/evaluate.py or tools/freeze.py, after the
# defaults, so an explicit flag wins (argparse: the last one counts).
#
# Settings (env): IMAGE (default ideaforge-jetson:dev), DATASET (default
# sample/dataset), MAPDIR (default sample/map), TEAM (default 5624), and
#   ASSETS   folder with models/ map/ preprocess/ dataset/ (kept outside the
#            repo). When set, eval and smoke default to MAPDIR=$ASSETS/map,
#            DATASET=$ASSETS/dataset and pass --models $ASSETS/models
#            --preprocess $ASSETS/preprocess, plus --ground-truth
#            $ASSETS/dataset/ground_truth_kit.csv if that file exists.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${KIT_DIR:-}" ]]; then
    KIT="$KIT_DIR"
elif [[ -f "$REPO/organiser_kit/harness/evaluate.py" ]]; then
    KIT="$REPO/organiser_kit"
else
    KIT="$REPO/../team_kit"
fi
IMAGE="${IMAGE:-ideaforge-jetson:dev}"
ASSETS="${ASSETS:-}"
if [[ -n "$ASSETS" ]]; then
    DATASET="${DATASET:-$ASSETS/dataset}"
    MAPDIR="${MAPDIR:-$ASSETS/map}"
else
    DATASET="${DATASET:-sample/dataset}"
    MAPDIR="${MAPDIR:-sample/map}"
fi
TEAM="${TEAM:-5624}"

[[ -f "$KIT/harness/evaluate.py" ]] || { echo "kit not found at $KIT (set KIT_DIR)" >&2; exit 1; }
cmd="${1:-}"; shift || true
cd "$REPO"

evaluate() {
    local asset_args=()
    if [[ -n "$ASSETS" ]]; then
        asset_args=(--models "$ASSETS/models" --preprocess "$ASSETS/preprocess")
        if [[ -f "$ASSETS/dataset/ground_truth_kit.csv" ]]; then
            asset_args+=(--ground-truth "$ASSETS/dataset/ground_truth_kit.csv")
        fi
    fi
    python3 "$KIT/harness/evaluate.py" --image "$IMAGE" --code code --models models \
        --map "$MAPDIR" --dataset "$DATASET" "${asset_args[@]}" "$@"
}

load_base() {
    local tar="${1:-}"
    [[ -n "$tar" && -f "$tar" ]] || { echo "usage: scripts/kit.sh load-base <uav-geoloc-base_jp6-arm64.tar.gz>" >&2; exit 2; }
    local want got
    want="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["file_sha256"])' "$KIT/base/published.json")"
    got="$(sha256sum "$tar" | cut -d' ' -f1)"
    if [[ "$got" != "$want" ]]; then
        echo "sha256 mismatch for $tar" >&2
        echo "  expected $want (organiser_kit/base/published.json)" >&2
        echo "  got      $got" >&2
        exit 1
    fi
    echo "sha256 ok: $got"
    docker load -i "$tar"
    python3 "$KIT/tools/freeze.py" --check-base
}

case "$cmd" in
    load-base)   load_base "${1:-}" ;;
    check-base)  python3 "$KIT/tools/freeze.py" --check-base ;;
    build-jetson) (cd "$KIT" && bash base/build.sh starter-arm64 --context "$REPO/docker/jetson" --tag "$IMAGE") ;;
    sample)      python3 "$KIT/harness/make_sample_data.py" sample/ --images "${1:-3}" ;;
    smoke)       evaluate --platform linux/arm64 --cpu "$@" ;;
    eval)        evaluate "$@" ;;
    freeze)      python3 "$KIT/tools/freeze.py" "$REPO" --image "$IMAGE" --team "$TEAM" "$@" ;;
    *) sed -n '2,10p' "${BASH_SOURCE[0]}" >&2; exit 2 ;;
esac

#!/usr/bin/env bash
# Cross-build our team image for the Jetson Orin, on an x86 PC, under QEMU.
#
#   scripts/build_arm64.sh [--tag TAG] [--export] [extra build.sh options]
#
# This is the image we submit. It is built FROM the published base image,
# which we load from the organizers' tar and never build ourselves.
#
# The build has no GPU and runs emulated: no torch.cuda call, no TensorRT
# engine build and no source compile belongs in the Dockerfile. It proves
# that the packages resolve on arm64 -- nothing about CUDA, speed or memory.
set -euo pipefail
# shellcheck source=_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"

TAG="ideaforgehp:dev"
ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag) TAG="$2"; shift 2 ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) ARGS+=("$1"); shift ;;
    esac
done

need_docker
need_qemu_arm64
need_arm64_base

need_working_dns "$ARM64_BASE"

note "checking the base is the published one"
python3 "$KIT/tools/freeze.py" --check-base "$ARM64_BASE"

note "building $TAG FROM $ARM64_BASE (emulated: this is slow)"
kit_build starter-arm64 --context "$ROOT/docker" --tag "$TAG" ${ARGS[@]+"${ARGS[@]}"}

cat >&2 <<MSG
--> built $TAG
    Smoke test it here (CPU, QEMU, proves only that it starts and answers):
      scripts/eval_pc.sh --arm64 --limit 3
    On a Jetson Orin, after docker save / docker load:
      docker run --rm --runtime nvidia --entrypoint python3 $TAG /opt/base/first_boot_check.py
      docker run --rm --runtime nvidia --entrypoint python3 $TAG /opt/starter/gpu_check.py
MSG

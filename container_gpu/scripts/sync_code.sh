#!/usr/bin/env bash
# Copy code/ and models/ from ../container_jetson (the single source) into container_gpu.
#   scripts/sync_code.sh           copy
#   scripts/sync_code.sh --check   exit 1 if the copies or the pins differ from the source, or the source has
#                                  uncommitted changes in code/, requirements.txt or Dockerfile
set -euo pipefail
case "${1:-}" in ""|--check) ;; *) echo "usage: $0 [--check]" >&2; exit 2;; esac
here="$(cd "$(dirname "$0")/.." && pwd)"
src="$here/../container_jetson"
[[ -d "$src/code" ]] || { echo "no $src/code" >&2; exit 2; }
excl=(--exclude=__pycache__ --exclude='*.pyc' --exclude=.gitkeep --exclude=.pytest_cache)
# low_alt weights and DEM tiles are not committed in ../container_jetson/models (only high_alt/weights is). While the
# source has no such folder, local copies in models/ are kept (not deleted, not compared); once it has one, it is
# synced and checked like everything else.
keep=()
for w in low_alt dem; do
    [[ -d "$src/models/$w" ]] || keep+=(--exclude="/$w/")
done

# version inside a wheel URL of the given Dockerfile: wheel_version <Dockerfile> torch|torchvision
wheel_version() { sed -n "s/.*\/$2-\([0-9][0-9.]*\)[+%-].*/\1/p" "$1" | head -1; }

if [[ "${1:-}" == "--check" ]]; then
    rc=0
    for d in code models; do
        [[ -d "$here/$d" ]] || { echo "DRIFT: $d/ missing, run scripts/sync_code.sh"; rc=1; continue; }
        x=("${excl[@]}"); [[ $d == models ]] && x+=("${keep[@]}")
        # -l -p: symlinks and permissions too (code/run and code/preprocess must stay executable)
        out="$(rsync -rlpcn --delete --itemize-changes "${x[@]}" "$src/$d/" "$here/$d/")"
        [[ -z "$out" ]] || { echo "DRIFT in $d/:"; echo "$out"; rc=1; }
    done
    cmp -s "$src/requirements.txt" "$here/requirements.txt" || { echo "DRIFT: requirements.txt differs"; rc=1; }
    # pins that must be identical across the two Dockerfiles
    for v in NUMPY_VERSION OPENCV_VERSION; do
        a="$(grep -m1 "^ARG $v=" "$src/Dockerfile" || true)"; b="$(grep -m1 "^ARG $v=" "$here/Dockerfile" || true)"
        [[ -n "$a" && "$a" == "$b" ]] || { echo "DRIFT: $v differs or is missing ('$a' vs '$b')"; rc=1; }
    done
    for p in torch torchvision; do
        a="$(wheel_version "$src/Dockerfile" "$p")"; b="$(wheel_version "$here/Dockerfile" "$p")"
        [[ -n "$a" && "$a" == "$b" ]] || { echo "DRIFT: $p wheel version differs or is unreadable (Jetson '$a' vs GPU '$b')"; rc=1; }
    done
    # the copy must come from committed code, so the committed container_gpu/code matches a commit of container_jetson
    if git -C "$src" rev-parse --git-dir >/dev/null 2>&1; then
        git -C "$src" diff --quiet HEAD -- code requirements.txt Dockerfile \
            || { echo "DRIFT: ../container_jetson has uncommitted changes (commit them, then sync again)"; rc=1; }
        [[ -z "$(git -C "$src" ls-files --others --exclude-standard -- code)" ]] \
            || { echo "DRIFT: ../container_jetson/code has untracked files"; rc=1; }
    fi
    [[ $rc -eq 0 ]] && echo "sync OK"
    exit $rc
fi

mkdir -p "$here/code" "$here/models"
for d in code models; do
    x=("${excl[@]}"); [[ $d == models ]] && x+=("${keep[@]}")
    rsync -a --delete "${x[@]}" "$src/$d/" "$here/$d/"
done
echo "synced code/ and models/ from container_jetson"

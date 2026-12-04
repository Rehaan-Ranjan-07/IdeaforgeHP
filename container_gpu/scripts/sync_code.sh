#!/usr/bin/env bash
# Copy code/ and models/ from ../container_jetson (the single source) into container_gpu.
#   scripts/sync_code.sh           copy
#   scripts/sync_code.sh --check   exit 1 if the copies or the pins differ from the source
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
src="$here/../container_jetson"
excl=(--exclude=__pycache__ --exclude='*.pyc' --exclude=.gitkeep)
# low_alt weights and DEM tiles are not in ../container_jetson/models yet: until they are, keep the local copies in
# models/ (not deleted, not compared). Once the source has them, they are synced and checked like everything else.
keep=()
for w in low_alt dem; do
    [[ -d "$src/models/$w" ]] || keep+=(--exclude="/$w/")
done

if [[ "${1:-}" == "--check" ]]; then
    rc=0
    for d in code models; do
        [[ -d "$here/$d" ]] || { echo "DRIFT: $d/ missing, run scripts/sync_code.sh"; rc=1; continue; }
        x=("${excl[@]}"); [[ $d == models ]] && x+=("${keep[@]}")
        out="$(rsync -rcn --delete --itemize-changes "${x[@]}" "$src/$d/" "$here/$d/")"
        [[ -z "$out" ]] || { echo "DRIFT in $d/:"; echo "$out"; rc=1; }
    done
    cmp -s "$src/requirements.txt" "$here/requirements.txt" || { echo "DRIFT: requirements.txt differs"; rc=1; }
    # pins that must be identical across the two Dockerfiles
    for v in NUMPY_VERSION OPENCV_VERSION; do
        a="$(grep -m1 "^ARG $v=" "$src/Dockerfile" || true)"; b="$(grep -m1 "^ARG $v=" "$here/Dockerfile" || true)"
        [[ "$a" == "$b" ]] || { echo "DRIFT: $v differs ($a vs $b)"; rc=1; }
    done
    tv="$(grep -o 'torch-[0-9.]*-' "$src/Dockerfile" | head -1 | sed 's/torch-\(.*\)-/\1/')"
    grep -q "ARG TORCH_VERSION=\"$tv\"" "$here/Dockerfile" || { echo "DRIFT: torch pin differs from Jetson ($tv)"; rc=1; }
    [[ $rc -eq 0 ]] && echo "sync OK"
    exit $rc
fi

mkdir -p "$here/code" "$here/models"
for d in code models; do
    x=("${excl[@]}"); [[ $d == models ]] && x+=("${keep[@]}")
    rsync -a --delete "${x[@]}" "$src/$d/" "$here/$d/"
done
echo "synced code/ and models/ from container_jetson"

#!/usr/bin/env bash
# Build, check, stage and freeze the team 5624 submission ON the Jetson, then test the frozen files.
# For a person to run step by step on the board (not run during preparation). Stops at the first failure.
# Every rule behind a step: container_jetson/SUBMISSION_CHECKLIST.md.
#
#   KIT=~/team_kit_endterm MODELS=/data/team5624/models TEAM_DIR=/data/team5624/team TAG=final12 \
#   X86_IMAGE_TAR=/media/usb/team5624-gpu_final12.tar PUBLIC_DATASETS="Copernicus DEM GLO-30; ..." \
#   MAP=~/map PRE=~/pre_final DATASET=~/devset \
#       container_jetson/tools/build_and_freeze_jetson.sh
#
# Steps (FROM_STEP=n restarts at step n; UNTIL_STEP=n stops after it):
#   0 preflight   board, docker/buildx, the WHOLE kit (base/published*.json), disk space, power mode
#   1 base        published Jetson base loaded (sha256 of the tar, then freeze.py --check-base)
#   2 build       docker build team5624-jetson:$TAG FROM uav-geoloc-base:jp6-arm64, then --check-base on it
#   3 image check gpu_check.py + every serve-time import, under the evaluation's docker flags
#   4 stage       tools/stage_submission.py --link: $TEAM_DIR/code + $TEAM_DIR/models, verified
#   5 x86 image   team5624-gpu:$TAG present (docker load of its tar), linux/amd64, FROM the published x86 twin
#   6 freeze      kit tools/freeze.py --image --image-x86 --team 5624 --public-datasets, then --check
#   7 test        kit harness/evaluate.py --submission $TEAM_DIR --preprocess $PRE (an existing preprocess output)
#
# Prerequisites (the person checks them before step 0):
# - The whole end-term kit on the board: harness/, tools/, interface/ AND base/published.json + base/published_x86.json.
#   evaluate.py:471-475 prints "no published base for linux/arm64 images; tools/freeze.py will refuse <image>" exactly
#   when <kit>/base/published.json is missing next to the tools/freeze.py it imports (freeze.load_published returns None);
#   freeze.py:455-456 then refuses with "no published linux/arm64 base (base/published.json): update the kit".
#   That is the 7.0.0 message from hi_test (run with kit/harness/evaluate.py). Copy the full kit; step 0 checks it.
# - The organisers' base tar uav-geoloc-base_jp6-arm64.tar.gz (2.4 GB, sha256 81efc39a...117f), unless
#   `freeze.py --check-base` already prints BASE OK on the board. A base BUILT on the board (container_jetson/bench
#   build_on_jetson.sh, base_kit/) has other layers: freeze.py refuses every image built FROM it (step 1 stops).
# - The GPU-server image team5624-gpu:$TAG, built FROM uav-geoloc-base:x86-twin on an x86_64 machine (no emulation),
#   either already loaded here or as a `docker save` tar in $X86_IMAGE_TAR (it holds the x86 base layers too: many GB).
#   Build it from container_gpu/ (README there; scripts/sync_code.sh --check first). Alternative with less transfer: run
#   steps 4-6 on the x86 machine with this Jetson image loaded there (freeze only saves images, it runs none).
# - $MODELS: the models folder (stage_submission.py --check-only passes), with dem/ tiles for the RELEASED map region.
# - $TEAM_DIR on ext4 (keeps the exec bits; exFAT does not), ideally on the same file system as $MODELS (hard links).
# - Free disk: ~4 GB for the build (kit README); at $TEAM_DIR the solution (~1.7 GB) + a full `docker save` of each
#   image written next to frozen/ before freeze.py strips the base layers (freeze.py:550-561; the x86 one is large);
#   ~4.1 GB under ~/.cache/uav-geoloc-base for evaluate.py --submission (freeze.py:248-289). Step 0 estimates it.
# - For step 7: $PRE made by THIS code's code/preprocess (high_alt FORMAT_VERSION 3, low_alt index with B/), on the map
#   $MAP, normally by `evaluate.py --submission ... --run-preprocess` on an x86 GPU machine (on the Jetson, --submission
#   would run preprocessing in the amd64 image); $DATASET = a dev set (images/ + metadata.csv). The frozen/ folder
#   must be complete here, image_x86.tar included (freeze.verify checks every image tar).
# - nvpmodel mode 2 (15 W on the Orin NX 16 GB; platform.md). evaluate.py stops otherwise (evaluate.py:380-388); on a
#   board without sudo, or an Orin Nano (15 W = mode 0), set ANY_POWER_MODE=1 (latency then not comparable).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_JETSON="$(cd "$HERE/.." && pwd)"                      # container_jetson/
: "${KIT:?set KIT to the end-term team kit folder (with harness/, tools/, base/)}"
: "${MODELS:?set MODELS to the models folder to freeze}"
: "${TEAM_DIR:?set TEAM_DIR to the team folder to stage (ext4)}"
: "${TAG:?set TAG, the tag of both images (team5624-jetson:TAG, team5624-gpu:TAG)}"
JETSON_IMAGE="${JETSON_IMAGE:-team5624-jetson:$TAG}"
X86_IMAGE="${X86_IMAGE:-team5624-gpu:$TAG}"
X86_IMAGE_TAR="${X86_IMAGE_TAR:-}"
BASE_TAG="uav-geoloc-base:jp6-arm64"
BASE_TAR="${BASE_TAR:-$KIT/uav-geoloc-base_jp6-arm64.tar.gz}"
FROM_STEP="${FROM_STEP:-0}"
UNTIL_STEP="${UNTIL_STEP:-7}"
SKIP_BUILD="${SKIP_BUILD:-0}"                              # 1: freeze an existing $JETSON_IMAGE (must pass step 2's check)
ANY_POWER_MODE="${ANY_POWER_MODE:-0}"
FORCE_STAGE="${FORCE_STAGE:-0}"
FORCE_DISK="${FORCE_DISK:-0}"
TEST_LIMIT="${TEST_LIMIT:-}"                               # optional: evaluate.py --limit N
LOG_DIR="${LOG_DIR:-$TEAM_DIR/../freeze_logs_$TAG}"
# The evaluation's container flags (SPEC 2 / evaluate.py RUN_FLAGS) + the Jetson GPU flag.
RUN_FLAGS=(--rm --network none --read-only --tmpfs /tmp:size=8g,exec -e HOME=/tmp --shm-size=2g --runtime nvidia)

mkdir -p "$LOG_DIR"
say() { printf '\n=== [%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
run_step() { [ "$1" -ge "$FROM_STEP" ] && [ "$1" -le "$UNTIL_STEP" ]; }
free_gb() { df -P -B1G "$1" | awk 'NR==2 {print $4}'; }
img_bytes() { docker image inspect -f '{{.Size}}' "$1" 2>/dev/null || echo 0; }

# ---------------------------------------------------------------------------------------------------- 0 preflight
if run_step 0; then
  say "0 preflight"
  [ -f /etc/nv_tegra_release ] || die "not a Jetson (/etc/nv_tegra_release missing)"
  head -1 /etc/nv_tegra_release
  grep -q "R36" /etc/nv_tegra_release || die "L4T is not R36.x (platform.md: JetPack 6.1+ / L4T R36.4)"
  command -v docker >/dev/null || die "docker not found"
  docker buildx version >/dev/null 2>&1 || die "docker buildx (BuildKit) missing: the Dockerfile uses RUN --mount"
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 8))' || die "python3 >= 3.8 needed for the kit tools"
  for f in harness/evaluate.py harness/score.py interface/validate_output.py tools/freeze.py \
           base/published.json base/published_x86.json; do
    [ -f "$KIT/$f" ] || die "$KIT/$f missing: copy the WHOLE end-term kit (without base/published*.json, evaluate.py warns \
'no published base for linux/arm64 images' and freeze.py refuses every image)"
  done
  python3 - "$KIT/base/published.json" <<'EOF' || die "base/published.json is not the end-term one"
import json, sys
p = json.load(open(sys.argv[1]))
assert p["platform"] == "linux/arm64" and p["layers"] == 24, p
assert p["chain_id"] == "sha256:9e762e22b018abc8541ed2e26e91efc19c584881a49566173be416a4ab080ae9", p["chain_id"]
print("published Jetson base:", p["image"], p["chain_id"][:19], "file", p["file"])
EOF
  mkdir -p "$TEAM_DIR"
  echo "free: docker root $(free_gb "$(docker info -f '{{.DockerRootDir}}')") GB | team folder $(free_gb "$TEAM_DIR") GB | home $(free_gb "$HOME") GB"
  [ "$(free_gb "$(docker info -f '{{.DockerRootDir}}')")" -ge 10 ] || [ "$FORCE_DISK" = 1 ] || \
    die "less than 10 GB free for Docker (base 4.1 GB + build ~4 GB + team layers); FORCE_DISK=1 to ignore"
  mode="$(nvpmodel -q 2>/dev/null | awk 'NF==1 && $1 ~ /^[0-9]+$/ {print $1}' | tail -1 || true)"
  echo "nvpmodel: $(nvpmodel -q 2>/dev/null | head -1 || echo unknown) (mode id ${mode:-?})"
  if [ "${mode:-}" != 2 ] && [ "$ANY_POWER_MODE" != 1 ]; then
    die "nvpmodel mode is ${mode:-unknown}, the evaluation runs mode 2 (15 W, Orin NX): sudo nvpmodel -m 2, or ANY_POWER_MODE=1 (step 7 then passes --any-power-mode)"
  fi
fi

# ---------------------------------------------------------------------------------------------------- 1 base
if run_step 1; then
  say "1 base: $BASE_TAG"
  if python3 "$KIT/tools/freeze.py" --check-base "$BASE_TAG"; then
    echo "already loaded"
  else
    if docker image inspect "$BASE_TAG" >/dev/null 2>&1; then
      die "$BASE_TAG exists but is NOT the published base (built on this board?). Rename it aside, then rerun:
  docker image tag $BASE_TAG uav-geoloc-base:jp6-selfbuilt && docker rmi $BASE_TAG
Every team image built FROM it must be rebuilt (step 2)."
    fi
    [ -f "$BASE_TAR" ] || die "base tar $BASE_TAR not found (set BASE_TAR)"
    want="$(python3 -c "import json; print(json.load(open('$KIT/base/published.json'))['file_sha256'])")"
    echo "sha256 of $BASE_TAR (expect $want)"
    echo "$want  $BASE_TAR" | sha256sum -c - || die "base tar checksum differs from base/published.json"
    docker load -i "$BASE_TAR"
    python3 "$KIT/tools/freeze.py" --check-base "$BASE_TAG" || die "loaded base fails --check-base"
  fi
fi

# ---------------------------------------------------------------------------------------------------- 2 build
if run_step 2; then
  say "2 build: $JETSON_IMAGE from $REPO_JETSON"
  if [ "$SKIP_BUILD" = 1 ]; then
    docker image inspect "$JETSON_IMAGE" >/dev/null 2>&1 || die "SKIP_BUILD=1 but $JETSON_IMAGE is not here"
    echo "SKIP_BUILD=1: using the existing $JETSON_IMAGE"
  else
    DOCKER_BUILDKIT=1 docker build --build-arg BASE_IMAGE="$BASE_TAG" -t "$JETSON_IMAGE" "$REPO_JETSON" 2>&1 \
      | tee "$LOG_DIR/build.log"
  fi
  arch="$(docker image inspect -f '{{.Os}}/{{.Architecture}}' "$JETSON_IMAGE")"
  [ "$arch" = linux/arm64 ] || die "$JETSON_IMAGE is $arch, must be linux/arm64 (freeze.py:449-451)"
  python3 "$KIT/tools/freeze.py" --check-base "$JETSON_IMAGE" | tee "$LOG_DIR/check_base_jetson.txt"
  grep -q "^BASE OK" "$LOG_DIR/check_base_jetson.txt" || die "$JETSON_IMAGE is not built FROM the published base"
  echo "image size (docker): $(( $(img_bytes "$JETSON_IMAGE") / 1000000 )) MB"
fi

# ---------------------------------------------------------------------------------------------------- 3 image check
if run_step 3; then
  say "3 image check (evaluation flags: ${RUN_FLAGS[*]})"
  docker run "${RUN_FLAGS[@]}" --entrypoint python3 "$JETSON_IMAGE" /opt/env/gpu_check.py | tee "$LOG_DIR/gpu_check.txt"
  docker run "${RUN_FLAGS[@]}" --entrypoint python3 "$JETSON_IMAGE" -c '
import importlib, os
mods = ["torch", "torchvision", "cv2", "numpy", "scipy", "rasterio", "pyproj", "timm", "peft", "transformers",
        "accelerate", "einops", "kornia", "loguru", "yacs", "joblib", "pytorch_lightning", "tqdm", "PIL", "yaml"]
for m in mods:
    importlib.import_module(m)
import torch, numpy, cv2
assert torch.cuda.is_available(), "CPU-only torch"
assert numpy.__version__ == "1.26.4", numpy.__version__
print("imports OK:", len(mods), "| torch", torch.__version__, "| cv2", cv2.__version__,
      "| HF_HUB_OFFLINE", os.environ.get("HF_HUB_OFFLINE"), "| TORCH_HOME", os.environ.get("TORCH_HOME"))
' | tee "$LOG_DIR/imports.txt"
fi

# ---------------------------------------------------------------------------------------------------- 4 stage
if run_step 4; then
  say "4 stage: $TEAM_DIR (code from $REPO_JETSON/code, models from $MODELS)"
  [ ! -e "$TEAM_DIR/frozen" ] || die "$TEAM_DIR/frozen exists: freeze.py refuses to overwrite it (freeze.py:520-524). \
Move it aside first, for example: mv $TEAM_DIR/frozen $TEAM_DIR/frozen_6dec (never change a handed-over frozen/)"
  extra=(); [ "$FORCE_STAGE" = 1 ] && extra+=(--force)
  python3 -B "$HERE/stage_submission.py" --code "$REPO_JETSON/code" --models "$MODELS" --out "$TEAM_DIR" --link \
    "${extra[@]}" 2>&1 | tee "$LOG_DIR/stage.txt"
  # The staged code imports in the image (read-only mounts, no network); models are not loaded here.
  docker run "${RUN_FLAGS[@]}" -v "$TEAM_DIR/code:/data/code:ro" -v "$TEAM_DIR/models:/data/models:ro" \
    -w /data/code --entrypoint python3 "$JETSON_IMAGE" -B -c '
import sys; sys.path.insert(0, "/data/code")
import altitude_router, pipeline_high, pipeline_low
print("staged code imports OK")' | tee -a "$LOG_DIR/stage.txt"
fi

# ---------------------------------------------------------------------------------------------------- 5 x86 image
if run_step 5; then
  say "5 x86 image: $X86_IMAGE"
  if ! docker image inspect "$X86_IMAGE" >/dev/null 2>&1; then
    [ -n "$X86_IMAGE_TAR" ] && [ -f "$X86_IMAGE_TAR" ] || die "$X86_IMAGE not loaded and X86_IMAGE_TAR not set / not found. \
Build it on an x86_64 machine FROM uav-geoloc-base:x86-twin (container_gpu), then: docker save $X86_IMAGE -o <tar>"
    docker load -i "$X86_IMAGE_TAR"
  fi
  arch="$(docker image inspect -f '{{.Os}}/{{.Architecture}}' "$X86_IMAGE")"
  [ "$arch" = linux/amd64 ] || die "$X86_IMAGE is $arch, must be linux/amd64"
  python3 "$KIT/tools/freeze.py" --check-base "$X86_IMAGE" | tee "$LOG_DIR/check_base_x86.txt"
  grep -q "^BASE OK.*linux/amd64" "$LOG_DIR/check_base_x86.txt" || die "$X86_IMAGE is not built FROM the published x86 twin"
fi

# ---------------------------------------------------------------------------------------------------- 6 freeze
if run_step 6; then
  say "6 freeze"
  : "${PUBLIC_DATASETS:?set PUBLIC_DATASETS exactly as declared in the report (at least: Copernicus DEM GLO-30)}"
  [ ! -e "$TEAM_DIR/frozen" ] || die "$TEAM_DIR/frozen exists (move it aside, see step 4)"
  [ ! -e "$TEAM_DIR/STAGED_PARTIAL.txt" ] || die "$TEAM_DIR was staged with --limit: stage it again (step 4)"
  [ ! -d "$TEAM_DIR/preprocess" ] || die "$TEAM_DIR/preprocess exists: it is never handed over; move it out"
  sol=$(du -sb -L "$TEAM_DIR/code" "$TEAM_DIR/models" | awk '{s+=$1} END {print s}')
  need=$(( (sol + $(img_bytes "$JETSON_IMAGE") + $(img_bytes "$X86_IMAGE")) / 1000000000 + 5 ))
  echo "free at $TEAM_DIR: $(free_gb "$TEAM_DIR") GB, estimated need ${need} GB (solution + full docker save of both images)"
  [ "$(free_gb "$TEAM_DIR")" -ge "$need" ] || [ "$FORCE_DISK" = 1 ] || die "not enough free disk at $TEAM_DIR; FORCE_DISK=1 to try anyway"
  python3 "$KIT/tools/freeze.py" "$TEAM_DIR" --image "$JETSON_IMAGE" --image-x86 "$X86_IMAGE" --team 5624 \
    --public-datasets "$PUBLIC_DATASETS" 2>&1 | tee "$LOG_DIR/freeze.txt"
  python3 "$KIT/tools/freeze.py" "$TEAM_DIR" --check | tee "$LOG_DIR/freeze_check.txt"
  grep -q "^FREEZE OK" "$LOG_DIR/freeze_check.txt" || die "freeze.py --check failed"
  grep "^freeze value" "$LOG_DIR/freeze.txt" > "$LOG_DIR/freeze_value.txt" || true
  ls -la "$TEAM_DIR/frozen"
  echo "Record the freeze value ($LOG_DIR/freeze_value.txt), back up $TEAM_DIR/frozen to a second disk, never edit it."
fi

# ---------------------------------------------------------------------------------------------------- 7 test
if run_step 7; then
  say "7 post-freeze test: evaluate.py --submission on this Jetson"
  : "${PRE:?set PRE to an existing preprocess output made by this code (see prerequisites)}"
  : "${MAP:?set MAP to the map folder that PRE was made from}"
  : "${DATASET:?set DATASET to a dev set (images/ + metadata.csv)}"
  python3 - "$PRE" <<'EOF' || die "PRE is not a complete preprocess output of this code"
import json, os, sys
pre = sys.argv[1]
idx = json.load(open(os.path.join(pre, "index.json")))
bad = {k: v.get("status") for k, v in idx["pipelines"].items() if v.get("status") != "ok"}
assert not bad, f"pipelines not ok in index.json: {bad}"
for m in ("high_alt/manifest.json", "low_alt/map_manifest.json"):
    assert os.path.isfile(os.path.join(pre, m)), f"{m} missing"
print("preprocess output:", pre, "| index.json written", idx.get("written"))
EOF
  extra=(); [ "$ANY_POWER_MODE" = 1 ] && extra+=(--any-power-mode); [ -n "$TEST_LIMIT" ] && extra+=(--limit "$TEST_LIMIT")
  echo "Tip: free the page cache first (evaluate.py drops it only as root); the board's evict_cache.py does it without root."
  python3 "$KIT/harness/evaluate.py" --submission "$TEAM_DIR" --preprocess "$PRE" --map "$MAP" --dataset "$DATASET" \
    --out "$LOG_DIR/eval_submission" "${extra[@]}" 2>&1 | tee "$LOG_DIR/eval_submission.txt"
  echo "Run folder: $LOG_DIR/eval_submission (results.csv, timing.csv, runtime_profile.csv, summary.json, serve.stderr.log)"
fi
say "done (steps $FROM_STEP..$UNTIL_STEP)"

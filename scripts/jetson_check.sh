#!/usr/bin/env bash
# Read-only readiness check for a Jetson Orin NX (JetPack 6, L4T R36.4) before
# a test run. Prints PASS / WARN / FAIL per item and exits 1 if any item FAILed.
# It never uses sudo and never changes anything (no docker load, no pull).
#
#   scripts/jetson_check.sh [--assets DIR] [--verify-hashes] [--dev-pc] [--image NAME]
#
#   --assets DIR      the assets folder (default: $ASSETS); checks its layout
#                     against docs/jetson/assets_manifest.txt
#   --verify-hashes   also run `sha256sum -c` on DIR/SHA256SUMS if it exists
#                     (reads every file: tens of GB, takes many minutes)
#   --dev-pc          testing the script on a PC: Jetson-only checks (aarch64,
#                     L4T release, nvpmodel, nvidia runtime, python 3.10)
#                     become WARN instead of FAIL
#   --image NAME      the base image to look for (default: the published tag)
#
# It cannot see the GPU working, TensorRT engines or timing: those only show
# in a real run (scripts/kit.sh eval; docs/JETSON_SETUP.md).
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KIT="${KIT_DIR:-$REPO/organiser_kit}"
MANIFEST="$REPO/docs/jetson/assets_manifest.txt"
ASSETS_DIR="${ASSETS:-}"
VERIFY=0
DEV_PC=0
BASE_IMAGE="uav-geoloc-base:jp6-arm64"
DOCKER_MIN_GB=30   # docker root: base (2.4 GB) + team image + a frozen image tar
WORK_MIN_GB=20     # this repo's disk: runs/ with a preprocess output per run

while [[ $# -gt 0 ]]; do
    case "$1" in
        --assets)        ASSETS_DIR="${2:?--assets needs a folder}"; shift 2 ;;
        --verify-hashes) VERIFY=1; shift ;;
        --dev-pc)        DEV_PC=1; shift ;;
        --image)         BASE_IMAGE="${2:?--image needs a name}"; shift 2 ;;
        -h|--help)       sed -n '2,18p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *)               echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

FAILS=0
WARNS=0
pass() { printf 'PASS  %s\n' "$1"; }
warn() { printf 'WARN  %s\n' "$1"; WARNS=$((WARNS + 1)); }
fail() { printf 'FAIL  %s\n' "$1"; FAILS=$((FAILS + 1)); }
info() { printf 'INFO  %s\n' "$1"; }
# A check that only makes sense on the Jetson: FAIL there, WARN on --dev-pc.
jetson_only() {
    if [[ "$DEV_PC" -eq 1 ]]; then warn "$1 (Jetson-only, --dev-pc)"; else fail "$1"; fi
}
free_gb() { df -Pk "$1" 2>/dev/null | awk 'NR==2 {printf "%d", $4 / 1048576}'; }

echo "== platform"
if [[ "$(uname -m)" == "aarch64" ]]; then pass "architecture aarch64"; else jetson_only "architecture is $(uname -m), expected aarch64"; fi
if [[ -f /etc/nv_tegra_release ]]; then
    rel="$(head -n1 /etc/nv_tegra_release)"
    if grep -q "R36 (release), REVISION: 4" /etc/nv_tegra_release; then
        pass "L4T R36.4 ($rel)"
    else
        jetson_only "L4T is not R36.4: $rel"
    fi
else
    jetson_only "/etc/nv_tegra_release not found (not a Jetson)"
fi
if command -v nvpmodel >/dev/null 2>&1; then
    # `nvpmodel -q` may need root on some images; try plain first, never sudo.
    pm="$(nvpmodel -q 2>&1 || true)"
    if grep -qE '(^2$|15W)' <<<"$pm"; then
        pass "power mode 2 / 15 W"
    else
        jetson_only "power mode is not 2 / 15 W ($(tr '\n' ' ' <<<"$pm")); set it with: sudo nvpmodel -m 2"
    fi
else
    jetson_only "nvpmodel not found"
fi
pyv="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true)"
if [[ "$pyv" == "3.10" ]]; then pass "python3 is 3.10"; else jetson_only "python3 is '${pyv:-missing}', expected 3.10"; fi

echo "== docker"
if command -v docker >/dev/null 2>&1; then
    if docker info >/dev/null 2>&1; then
        pass "docker daemon reachable"
        if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia; then
            pass "docker nvidia runtime present"
        else
            jetson_only "docker has no nvidia runtime (see docs/JETSON_SETUP.md, prerequisites)"
        fi
        droot="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || true)"
        if [[ -n "$droot" && -d "$droot" ]]; then
            g="$(free_gb "$droot")"
            if [[ -n "$g" && "$g" -ge "$DOCKER_MIN_GB" ]]; then pass "docker root $droot: ${g} GB free (>= $DOCKER_MIN_GB)"; else fail "docker root $droot: ${g:-?} GB free, need >= $DOCKER_MIN_GB"; fi
        else
            warn "docker root not readable here; free space on it not checked"
        fi
    else
        fail "docker is installed but the daemon is not reachable (is your user in the docker group?)"
    fi
    if docker buildx version >/dev/null 2>&1; then pass "docker buildx available"; else fail "docker buildx not available"; fi
else
    fail "docker not installed"
fi
g="$(free_gb "$REPO")"
if [[ -n "$g" && "$g" -ge "$WORK_MIN_GB" ]]; then pass "repo disk: ${g} GB free (>= $WORK_MIN_GB)"; else fail "repo disk: ${g:-?} GB free, need >= $WORK_MIN_GB for runs/"; fi

echo "== base image"
if ! command -v docker >/dev/null 2>&1 || ! docker info >/dev/null 2>&1; then
    fail "base image $BASE_IMAGE not checked (docker unavailable)"
elif ! docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
    fail "base image $BASE_IMAGE not loaded: scripts/kit.sh load-base <tar>"
elif out="$(python3 "$KIT/tools/freeze.py" --check-base "$BASE_IMAGE" 2>&1)"; then
    pass "$out"
else
    fail "base image is not the published one: $out"
fi

echo "== repository"
if python3 "$REPO/scripts/check_guidelines.py" >/dev/null 2>&1; then
    pass "scripts/check_guidelines.py"
else
    fail "scripts/check_guidelines.py reports problems (run it to see them)"
fi

echo "== assets"
if [[ -z "$ASSETS_DIR" ]]; then
    info "no assets folder given (--assets DIR or ASSETS=DIR): layout not checked"
elif [[ ! -d "$ASSETS_DIR" ]]; then
    fail "assets folder $ASSETS_DIR does not exist"
else
    ASSETS_DIR="$(cd "$ASSETS_DIR" && pwd)"
    ag="$(free_gb "$ASSETS_DIR")"
    info "assets: $ASSETS_DIR (${ag:-?} GB free on its disk)"
    case "$ASSETS_DIR/" in
        "$REPO"/*) fail "assets folder is inside the repo; keep it outside (Docker bind mounts cannot follow symlinks, and nothing here may be committed)" ;;
    esac
    missing_req=0
    while read -r kind rel glob; do
        [[ -z "${kind:-}" || "$kind" == \#* ]] && continue
        p="$ASSETS_DIR/$rel"
        ok=1
        if [[ "$rel" == */ ]]; then
            [[ -d "$p" ]] || ok=0
            if [[ "$ok" -eq 1 && -n "${glob:-}" ]]; then
                [[ -n "$(find -L "$p" -type f -name "$glob" -print -quit 2>/dev/null)" ]] || ok=0
            fi
        else
            [[ -f "$p" ]] || ok=0
        fi
        if [[ "$ok" -eq 1 ]]; then
            pass "$rel${glob:+ ($glob)}"
        elif [[ "$kind" == "R" ]]; then
            fail "missing required: $rel${glob:+ (no file matching $glob)}"
            missing_req=1
        else
            warn "missing optional: $rel${glob:+ (no file matching $glob)}"
        fi
    done < <(sed 's/[[:space:]]*$//' "$MANIFEST")
    [[ "$missing_req" -eq 0 ]] && info "all required asset paths present"
    # A symlink that leaves its mounted folder is dangling inside the container.
    for sub in models map preprocess dataset; do
        [[ -d "$ASSETS_DIR/$sub" ]] || continue
        root="$(cd "$ASSETS_DIR/$sub" && pwd -P)"
        while IFS= read -r l; do
            tgt="$(readlink -f "$l" 2>/dev/null || true)"
            case "$tgt/" in
                "$root"/*) ;;
                *) fail "symlink leaves its folder (dangling in the container): ${l#"$ASSETS_DIR"/} -> $tgt" ;;
            esac
        done < <(find "$ASSETS_DIR/$sub" -type l 2>/dev/null)
    done
    if [[ -f "$ASSETS_DIR/SHA256SUMS" ]]; then
        if [[ "$VERIFY" -eq 1 ]]; then
            if (cd "$ASSETS_DIR" && sha256sum -c --quiet SHA256SUMS); then pass "SHA256SUMS verified"; else fail "SHA256SUMS: some files differ or are missing"; fi
        else
            info "SHA256SUMS present; add --verify-hashes to check every file (slow)"
        fi
    elif [[ "$VERIFY" -eq 1 ]]; then
        warn "--verify-hashes given but $ASSETS_DIR/SHA256SUMS does not exist"
    fi
fi

echo
echo "summary: $FAILS FAIL, $WARNS WARN"
[[ "$FAILS" -eq 0 ]]

# Shared helpers. Source it; do not run it.
# shellcheck shell=bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[1]}")/.." && pwd)"
KIT="$ROOT/kit"
ARM64_BASE="uav-geoloc-base:jp6-arm64"
BASE_TAR="uav-geoloc-base_jp6-arm64.tar.gz"

die() { echo "ERROR: $*" >&2; exit 1; }
note() { echo "--> $*" >&2; }

need_docker() {
    command -v docker >/dev/null 2>&1 || die "docker is not installed"
    docker buildx version >/dev/null 2>&1 || \
        die "docker buildx (BuildKit) is missing. The Dockerfile needs --mount=type=cache."
}

have_image() { docker image inspect "$1" >/dev/null 2>&1; }

# kit/base/build.sh is not executable as exported, so always call it with bash.
kit_build() { bash "$KIT/base/build.sh" "$@"; }

need_arm64_base() {
    have_image "$ARM64_BASE" && return 0
    cat >&2 <<MSG
ERROR: the published base image $ARM64_BASE is not loaded.

It is the one image we may not build ourselves: kit/tools/freeze.py checks
the base layer chain ID from kit/base/published.json, and a self-built base
has different layers. Load the tar the organizers gave us:

  sha256sum $BASE_TAR     # compare with file_sha256 in kit/base/published.json
  docker load -i $BASE_TAR
  python3 kit/tools/freeze.py --check-base    # must print BASE OK
MSG
    exit 1
}

native_arm64() { [[ "$(uname -m)" == "aarch64" || "$(uname -m)" == "arm64" ]]; }

need_qemu_arm64() {
    native_arm64 && return 0   # a Jetson builds and runs arm64 natively
    grep -qs . /proc/sys/fs/binfmt_misc/qemu-aarch64 && return 0
    cat >&2 <<'MSG'
ERROR: arm64 emulation is not registered, so an arm64 build or run will
fail with "exec format error". Register it (needed again after a reboot):

  docker run --privileged --rm tonistiigi/binfmt --install arm64
MSG
    exit 1
}

warn_no_nvidia() {
    if ! docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia; then
        note "WARNING: docker has no 'nvidia' runtime on this machine."
        note "         GPU runs need the NVIDIA Container Toolkit (BUILD_WITHOUT_JETSON.md section 1)."
        note "         Without it, use --cpu. A CPU run proves nothing about speed, memory or TensorRT."
    fi
}

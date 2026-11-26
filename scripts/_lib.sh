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

need_qemu_arm64() {
    grep -qs . /proc/sys/fs/binfmt_misc/qemu-aarch64 && return 0
    cat >&2 <<'MSG'
ERROR: arm64 emulation is not registered, so an arm64 build or run will
fail with "exec format error". Register it (needed again after a reboot):

  docker run --privileged --rm tonistiigi/binfmt --install arm64
MSG
    exit 1
}

# Every host the build downloads from. If one of these does not resolve
# inside a container, the build will die partway through -- so find out in
# two seconds rather than forty minutes.
#
# The published base's apt sources are ports.ubuntu.com alone, so
# archive.ubuntu.com went with the retired x86 twin. download-r2.pytorch.org
# stays: container/Dockerfile keeps its dormant amd64 branch, because that file
# ships as the submission's container/Dockerfile and must go on describing
# the image that was frozen. tests/test_build_contract.py holds the two in
# step, so this list shrinks only when the Dockerfile does.
BUILD_HOSTS="developer.download.nvidia.com pypi.jetson-ai-lab.io \
download-r2.pytorch.org pypi.org files.pythonhosted.org ports.ubuntu.com"

dns_fix_message() {
    cat >&2 <<'MSG'
       Containers do NOT use systemd-resolved. /etc/resolv.conf on the host
       points at the 127.0.0.53 stub, which is meaningless inside a container,
       so Docker hands containers the raw upstream resolver instead -- with no
       cache and no fallback. If that one server stutters, a long build dies.

       If, and only if, that is what just happened, you can give the daemon
       redundant resolvers:

         scripts/setup_docker_dns.sh --dry-run    # inspect first
         scripts/setup_docker_dns.sh

       Read that script's header before running it: it REPLACES the container
       resolver list, which makes things worse on some networks. Most machines
       never need it.
MSG
}

# Check DNS the only way that counts: from inside a container, against the
# hosts this build actually fetches from.
need_working_dns() {
    local image="${1:?need_working_dns IMAGE}" resolvers count failed
    resolvers=$(docker run --rm --entrypoint cat "$image" /etc/resolv.conf 2>/dev/null \
                | awk '/^nameserver/{printf "%s ", $2}')
    count=$(printf '%s' "$resolvers" | wc -w)
    note "container resolvers: ${resolvers:-<none>} ($count)"
    failed=$(docker run --rm --entrypoint sh "$image" -c \
        'for h in '"$BUILD_HOSTS"'; do getent hosts "$h" >/dev/null 2>&1 || echo "$h"; done' \
        2>/dev/null)
    if [[ -n "$failed" ]]; then
        echo "ERROR: these build hosts do not resolve inside a container:" >&2
        printf '         %s\n' $failed >&2
        dns_fix_message
        exit 1
    fi
    note "DNS OK: all $(printf '%s' "$BUILD_HOSTS" | wc -w) build hosts resolve in a container"
    # One resolver that works is fine. It is only worth noting as context if
    # something later fails, so it is not a warning.
    [[ "$count" -le 1 ]] && note "      (single resolver, no fallback -- only matters if a build later stalls)"
    return 0
}

warn_no_nvidia() {
    if ! docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia; then
        note "WARNING: docker has no 'nvidia' runtime on this machine."
        note "         GPU runs need the NVIDIA Container Toolkit (BUILD_WITHOUT_JETSON.md section 1)."
        note "         Without it, use --cpu. A CPU run proves nothing about speed, memory or TensorRT."
    fi
}

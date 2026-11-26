#!/usr/bin/env bash
# OPTIONAL REMEDY -- do not run this as routine setup.
#
#   scripts/setup_docker_dns.sh [--dry-run] [resolver ...]
#
# Most machines never need this. Run it ONLY if a build or the DNS
# preflight in scripts/_lib.sh actually reports that build hosts do not
# resolve inside a container. If DNS works, changing it can only make
# things worse.
#
# WHAT IT DOES, AND WHY THAT CAN BACKFIRE
#
# It sets the "dns" key in the Docker daemon config, which REPLACES the
# resolver list containers get -- it does not add a fallback. That is the
# right move when the inherited resolver is broken, and the wrong move
# when it is doing something the replacements cannot:
#
#   * firewalld (default on Fedora/RHEL) may block the container bridge
#     from reaching external resolvers, so public DNS fails where the
#     local one worked. Fix the firewall instead:
#       sudo firewall-cmd --permanent --zone=trusted --add-interface=docker0
#       sudo firewall-cmd --reload
#   * IPv6-only networks with NAT64/DNS64 need the local resolver to
#     synthesise AAAA records. A public resolver will not, and an
#     IPv4-only container then has no route at all.
#   * Split-horizon or corporate DNS resolves internal names that public
#     resolvers have never heard of.
#   * Some networks block outbound port 53 to anything but their own
#     resolver, so every replacement silently times out.
#
# In all of those, the local resolver is the right one and this script is
# the wrong tool. That is why it is opt-in.
#
# WHY IT EXISTS AT ALL
#
# On a host running systemd-resolved, /etc/resolv.conf points at the stub
# 127.0.0.53, which is meaningless inside a container, so Docker copies
# the raw upstream resolver out of /run/systemd/resolve/resolv.conf:
#
#   host       app -> systemd-resolved (cache + fallback) -> upstream
#   container  app -> that one upstream, directly, no cache, no fallback
#
# We lost two x86-twin builds to that single server stuttering on a mobile
# link: the first got a bogus address for developer.download.nvidia.com
# and timed out on every .deb, the second never fetched the apt index.
#
# This only affects OUR builds and preprocessing. The evaluation runs with
# --network none (SPEC section 2) and resolves nothing, so no submission
# can ever be affected by DNS.
#
# SCOPE
#
# Written for rootful Docker CE, which uses /etc/docker/daemon.json.
# It is NOT right for:
#   * rootless Docker  -> ~/.config/docker/daemon.json, restart with
#                         systemctl --user restart docker
#   * podman           -> /etc/containers/containers.conf, [containers]
#                         dns_servers = [...]
# On those, set the equivalent key by hand rather than running this.
#
# It needs sudo and restarts Docker. It merges into any existing
# /etc/docker/daemon.json rather than overwriting it, and keeps a backup.
set -euo pipefail

DRY=0
RESOLVERS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,60p' "$0"; exit 0 ;;
        *) RESOLVERS+=("$1"); shift ;;
    esac
done
# Quad9 and Cloudflare first: both filter nothing we need and neither is
# the ISP resolver that failed on us. Google last as a third opinion.
[[ ${#RESOLVERS[@]} -gt 0 ]] || RESOLVERS=(9.9.9.9 1.1.1.1 8.8.8.8)

CONF=/etc/docker/daemon.json

echo "--> checking the resolvers answer before configuring them" >&2
for r in "${RESOLVERS[@]}"; do
    if python3 -c "
import socket,struct,random,sys
tid=random.randint(0,65535)
p=struct.pack('>HHHHHH',tid,0x0100,1,0,0,0)
for part in 'pypi.org'.split('.'): p+=bytes([len(part)])+part.encode()
p+=b'\x00'+struct.pack('>HH',1,1)
s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.settimeout(5)
try: s.sendto(p,('$r',53)); s.recvfrom(4096)
except Exception: sys.exit(1)
" 2>/dev/null; then
        echo "    ok    $r" >&2
    else
        echo "    FAIL  $r does not answer -- not adding it" >&2
        RESOLVERS=("${RESOLVERS[@]/$r}")
    fi
done
RESOLVERS=($(printf '%s\n' "${RESOLVERS[@]}" | grep -v '^$' || true))
[[ ${#RESOLVERS[@]} -gt 0 ]] || { echo "ERROR: no resolver answered; check the link first" >&2; exit 1; }

NEW_JSON=$(python3 - "$CONF" "${RESOLVERS[@]}" <<'PY'
import json, os, sys
conf, resolvers = sys.argv[1], sys.argv[2:]
data = {}
if os.path.exists(conf):
    with open(conf) as f:
        text = f.read().strip()
    if text:
        data = json.loads(text)          # fails loudly on a malformed file
data["dns"] = resolvers
print(json.dumps(data, indent=2))
PY
)

echo >&2
echo "--> $CONF would become:" >&2
echo "$NEW_JSON" >&2
echo >&2

if (( DRY )); then
    echo "--> dry run, nothing written" >&2
    exit 0
fi

sudo mkdir -p /etc/docker
if [[ -f "$CONF" ]]; then
    BACKUP="$CONF.bak.$(date +%Y%m%d-%H%M%S)"
    sudo cp -a "$CONF" "$BACKUP"
    echo "--> backed up the old file to $BACKUP" >&2
fi
printf '%s\n' "$NEW_JSON" | sudo tee "$CONF" >/dev/null
echo "--> restarting Docker" >&2
sudo systemctl restart docker

echo "--> verifying from inside a container" >&2
sleep 2
docker run --rm --entrypoint cat alpine:latest /etc/resolv.conf 2>/dev/null \
    | grep '^nameserver' >&2 \
    || echo "    (pull an image first to verify; config is written)" >&2
echo "--> done. Re-run a build preflight to confirm: scripts/build_arm64.sh --help" >&2

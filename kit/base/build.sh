#!/usr/bin/env bash
# Build the kit images from versions.env.
#
#   ./build.sh arm64                  # base (organizers only: teams load the published base, see README.md)
#   ./build.sh x86                    # x86 development twin of the base
#   ./build.sh starter-arm64          # optional PyTorch + OpenCV starter, FROM the arm64 base
#   ./build.sh starter-x86            # the same starter, FROM the x86 twin
#
# Options:
#   --export        also write <tag>.tar for offline `docker load`
#   --tag TAG       image tag (default values below)
#   --context DIR   starter only: build your own copy of starter/ instead
#   --arg K=V       extra --build-arg (repeatable)
#
# Each line of versions.env that is not a comment goes to the build as a
# --build-arg. Base images build with the buildx builder from
# BUILD_WITHOUT_JETSON.md. The layer cache is in .buildx-cache/<tag>/, so a
# rebuild does only the changed layers again. Run only one build at a time
# for each cache directory. Concurrent builds that share it break the cache
# export. Starter images build with the default Docker builder, because a
# docker-container builder cannot see a base image that exists only in the
# local image store.
set -euo pipefail

TARGET="${1:?usage: build.sh arm64|x86|starter-arm64|starter-x86 [--export] [--tag TAG] [--context DIR] [--arg K=V]...}"
shift
EXPORT=; TAG=; CONTEXT=; EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --export)  EXPORT=1; shift ;;
        --tag)     TAG="$2"; shift 2 ;;
        --context) CONTEXT="$(cd "$2" && pwd)"; shift 2 ;;
        --arg)     EXTRA_ARGS+=(--build-arg "$2"); shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
cd "$(dirname "$0")"
CONTEXT="${CONTEXT:-../starter}"

BUILD_ARGS=()
while IFS='=' read -r k v; do
    [[ -z "$k" || "$k" == \#* ]] && continue
    BUILD_ARGS+=(--build-arg "$k=$v")
done < versions.env

BASE_PREFIX="${TAG_PREFIX:-uav-geoloc-base}"
STARTER=
case "$TARGET" in
    arm64) PLATFORM=linux/arm64; FILE=Dockerfile.jp6-base; TAG="${TAG:-$BASE_PREFIX:jp6-arm64}"; CTX=. ;;
    x86)   PLATFORM=linux/amd64; FILE=Dockerfile.x86-twin; TAG="${TAG:-$BASE_PREFIX:x86-twin}"; CTX=. ;;
    starter-arm64) PLATFORM=linux/arm64; STARTER=1; TAG="${TAG:-uav-geoloc-starter:jp6-arm64}"
                   EXTRA_ARGS+=(--build-arg "BASE_IMAGE=$BASE_PREFIX:jp6-arm64") ;;
    starter-x86)   PLATFORM=linux/amd64; STARTER=1; TAG="${TAG:-uav-geoloc-starter:x86}"
                   EXTRA_ARGS+=(--build-arg "BASE_IMAGE=$BASE_PREFIX:x86-twin") ;;
    *) echo "unknown target $TARGET" >&2; exit 2 ;;
esac
SLUG="${TAG//[:\/]/_}"

# A starter Dockerfile repeats the pins as ARG defaults, so that a plain
# `docker build` works on a Jetson. build.sh passes the versions.env values,
# which override those defaults. Check the Dockerfile that is built, so
# that both ways give the same image.
if [[ -n "$STARTER" ]]; then
    while IFS='=' read -r k v; do
        [[ -z "$k" || "$k" == \#* ]] && continue
        if def=$(grep -m1 "^ARG $k=" "$CONTEXT/Dockerfile") && [[ "$def" != "ARG $k=\"$v\"" ]]; then
            echo "ERROR $CONTEXT/Dockerfile: the default of $k differs from base/versions.env." >&2
            echo "      build.sh would use the versions.env value. Change both to the same value." >&2
            exit 1
        fi
    done < versions.env
fi

start=$(date +%s)
if [[ -n "$STARTER" ]]; then
    CTX="$CONTEXT"; FILE="$CONTEXT/Dockerfile"
    docker buildx build --builder default --platform "$PLATFORM" -f "$FILE" -t "$TAG" \
        "${BUILD_ARGS[@]}" "${EXTRA_ARGS[@]}" --load "$CTX"
    [[ -n "$EXPORT" ]] && docker save "$TAG" -o "${SLUG}.tar"
else
    if [[ -n "$EXPORT" ]]; then
        OUTPUT=(--output "type=docker,dest=${SLUG}.tar")
    else
        OUTPUT=(--load)
    fi
    docker buildx build --platform "$PLATFORM" -f "$FILE" -t "$TAG" \
        "${BUILD_ARGS[@]}" "${EXTRA_ARGS[@]}" \
        --cache-from "type=local,src=.buildx-cache/$SLUG" \
        --cache-to "type=local,dest=.buildx-cache/$SLUG,mode=max" \
        "${OUTPUT[@]}" "$CTX"
fi
echo "built $TAG for $PLATFORM in $(( $(date +%s) - start ))s"

if [[ -z "$EXPORT" || -n "$STARTER" ]]; then
    docker image inspect "$TAG" --format 'image id: {{.Id}} | size: {{.Size}} bytes'
fi

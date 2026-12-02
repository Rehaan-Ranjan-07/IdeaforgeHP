#!/usr/bin/env bash
# Freeze the submission. interface/SPEC.md section 5.
#
#   scripts/freeze.sh --team ID --image TAG [--preprocess-image TAG]
#                     [--public-datasets "..."] [--preprocess-hardware "..."]
#
# Writes frozen/ at the repo root: solution.tar (code/ + models/ +
# preprocess/), image.tar, freeze.json. Then prints the freeze value --
# the sha256 of freeze.json -- which we submit before the deadline.
#
# frozen/ CANNOT BE REMADE: a rebuilt image gets a different digest. Back
# it up to a second disk before doing anything else, and never touch it.
#
# The image must be the arm64 one, built FROM the published base. An x86
# development image is refused, by design.
set -euo pipefail
# shellcheck source=_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"

TEAM=""; IMAGE=""; PASS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --team)  TEAM="$2"; PASS+=(--team "$2"); shift 2 ;;
        --image) IMAGE="$2"; PASS+=(--image "$2"); shift 2 ;;
        -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
        *) PASS+=("$1"); shift ;;
    esac
done
[[ -n "$TEAM"  ]] || die "--team is required"
# The team code goes into freeze.json, so it goes into the submission, and a
# freeze cannot be remade. The 2026-11-09T13:03Z row of docs/submissions.md
# is what happens when the placeholder slips through.
[[ "$TEAM" == "TEAMCODE" ]] && die "--team is the placeholder TEAMCODE. Pass the registered team code."
[[ -n "$IMAGE" ]] || die "--image is required (the arm64 team image)"

need_docker
need_arm64_base
have_image "$IMAGE" || die "image $IMAGE not found"

# A freeze is a commitment: refuse to make one from a tree we cannot name.
cd "$ROOT"
if [[ -n "$(git status --porcelain)" ]]; then
    git status --short >&2
    die "the working tree is dirty. Commit everything first: the freeze must be reproducible from a known commit."
fi
COMMIT="$(git rev-parse --short HEAD)"

note "cleaning strays that would otherwise be frozen into solution.tar"
find code models preprocess -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
find code models preprocess -name '*.pyc' -delete 2>/dev/null || true

note "checking $IMAGE is built FROM the published base"
python3 "$KIT/tools/freeze.py" --check-base "$IMAGE"

note "freezing from commit $COMMIT"
LOG="$(mktemp)"
python3 "$KIT/tools/freeze.py" "$ROOT" "${PASS[@]}" | tee "$LOG"
VALUE="$(awk '/^freeze value /{print $3}' "$LOG")"
STORAGE="$(awk '/^storage /{$1=""; print substr($0,2)}' "$LOG")"
rm -f "$LOG"
[[ -n "$VALUE" ]] || die "could not read the freeze value from freeze.py output"

printf '| %s | %s | %s | %s | %s | %s |\n' \
    "$(date -u +%Y-%m-%dT%H:%MZ)" "$TEAM" "$COMMIT" "$IMAGE" "$STORAGE" "$VALUE" \
    >> "$ROOT/docs/submissions.md"

cat >&2 <<MSG

--> freeze value: $VALUE
    Logged in docs/submissions.md.

    Next, in this order:
      1. Back up frozen/ to a second disk. It cannot be remade.
      2. Submit the freeze value before the deadline.
      3. Tag the commit:
           git tag -a freeze-$(date -u +%Y%m%d-%H%M) -m "freeze $VALUE (team $TEAM)"
      4. Test exactly what we hand over:
           python3 kit/harness/evaluate.py --submission . --freeze-value $VALUE \\
               --map <map> --dataset <dev set>
      5. Verify any time with:
           python3 kit/tools/freeze.py . --check $VALUE
MSG

#!/usr/bin/env bash
# Run our solution through the official harness, exactly as the evaluation
# does: offline, read-only, one image at a time, 30 s each.
#
#   scripts/eval_pc.sh [--image TAG] [--map DIR] [--dataset DIR]
#                      [--arm64] [--cpu] [--limit N] [--shuffle SEED]
#                      [--run-preprocess] [extra evaluate.py options]
#
#   --arm64   run the Jetson image (default tag ideaforgehp:dev). On an x86 PC
#             it runs under QEMU on the CPU (a smoke test: it proves the image
#             starts and answers, nothing more). On a Jetson it runs natively
#             on the GPU. The x86 development twin is retired, so --image has
#             no default without --arm64.
#   --cpu     no GPU. Required on a machine without an NVIDIA GPU.
#   On a Jetson that is not in nvpmodel mode 2 (for example an Orin Nano, whose
#   15 W mode is mode 0), add --any-power-mode; its latency is only a proxy.
#
# With no --map/--dataset it makes a synthetic sample set, which tests the
# interface and not a method: every answer scores 0 by construction. Point
# it at the development set to get a real score.
set -euo pipefail
# shellcheck source=_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"

IMAGE=""; MAP=""; DATASET=""; ARM64=0; EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --image)   IMAGE="$2"; shift 2 ;;
        --map)     MAP="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --arm64)   ARM64=1; shift ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done

need_docker
if (( ARM64 )) && native_arm64; then
    IMAGE="${IMAGE:-ideaforgehp:dev}"
    note "native arm64 run on this Jetson (GPU)"
elif (( ARM64 )); then
    need_qemu_arm64
    IMAGE="${IMAGE:-ideaforgehp:dev}"
    EXTRA+=(--platform linux/arm64 --cpu)
    note "arm64 QEMU smoke test: CPU only, slow, no GPU/TensorRT/latency meaning"
else
    # The x86 development twin is retired, so there is no native default left.
    [[ -n "$IMAGE" ]] || die "no image. Use --arm64 for the QEMU smoke test on the
       submission image, or pass --image TAG if you still have a native one."
    warn_no_nvidia
fi
have_image "$IMAGE" || die "image $IMAGE not found. Build it: scripts/build_arm64.sh"

# Sample data if none was given. --images 3 keeps an emulated run bearable.
if [[ -z "$MAP" || -z "$DATASET" ]]; then
    SAMPLE="$ROOT/sample"
    if [[ ! -d "$SAMPLE/dataset/images" ]]; then
        note "making a synthetic sample set in $SAMPLE"
        python3 "$KIT/harness/make_sample_data.py" "$SAMPLE" --images $(( ARM64 ? 3 : 8 ))
    fi
    MAP="${MAP:-$SAMPLE/map}"
    DATASET="${DATASET:-$SAMPLE/dataset}"
    note "synthetic data: a score of 0 here means nothing about the method"
fi

OUT="$ROOT/runs/$(date +%Y%m%d_%H%M%S)"
note "harness -> $OUT"
python3 "$KIT/harness/evaluate.py" \
    --image "$IMAGE" \
    --code "$ROOT/code" \
    --models "$ROOT/models" \
    --map "$MAP" \
    --dataset "$DATASET" \
    --out "$OUT" \
    ${EXTRA[@]+"${EXTRA[@]}"}

# evaluate.py already validates and scores. Re-run both standalone so a
# change in our own wiring cannot hide a contract break.
echo
note "independent re-check of $OUT/results.csv"
# Check only the images the harness ran (timing.csv), so --limit N does not
# count the rest as missing. The subset carries lat_gtruth: it stays under
# runs/, whose metadata.csv files are gitignored.
META="$OUT/metadata.csv"
python3 - "$DATASET/metadata.csv" "$OUT/timing.csv" "$META" <<'PY'
import csv, sys
src, timing, dst = sys.argv[1:]
with open(timing, newline="") as f:
    ran = {r["filename"] for r in csv.DictReader(f)}
with open(src, newline="") as f, open(dst, "w", newline="") as g:
    rd = csv.DictReader(f)
    w = csv.DictWriter(g, fieldnames=rd.fieldnames)
    w.writeheader()
    w.writerows(r for r in rd if r["filename"] in ran)
PY
python3 "$KIT/interface/validate_output.py" "$OUT/results.csv" --metadata "$META"
if grep -qi "lat_gtruth" "$META"; then
    python3 "$KIT/harness/score.py" "$OUT/results.csv" "$META"
else
    note "no ground truth in $DATASET/metadata.csv: not scored"
fi
[[ -f "$OUT/score.json" ]] && { echo; note "score.json:"; cat "$OUT/score.json"; }
echo
note "run folder: $OUT"
note "results.csv timing.csv runtime_profile.csv serve.stderr.log summary.json score.json"

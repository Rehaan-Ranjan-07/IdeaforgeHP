#!/usr/bin/env bash
# sobel3 CFOG + top-K coarse candidates + height-scale sweep (10-50 C) + tile-consensus refusal (>= 4 of 9 tiles within 2 sigma) - whole-area (5 km) preset.
# Usage (from this folder):
#   ./run_pipeline.sh <frames folder> <metadata csv> <map1.tif,map2.tif> <dem folder | none> [out.csv] [extra run_frame.py flags...]
#   e.g. ./run_pipeline.sh frames meta.csv a.tif,b.tif dem pred.csv --topk 8 --reject absgap
#   baseline (RAW-CFOG-like: Sobel 3x3, 16 candidates, refusal off, no height sweep): add  --topk 16 --reject off --height-temps none
set -euo pipefail
export KMP_DUPLICATE_LIB_OK=TRUE        # torch + rasterio load two OpenMP runtimes on the conda env; harmless elsewhere
images=$1; meta=$2; maps=$3; dem=$4; out=${5:-pred.csv}; shift $(( $# < 5 ? $# : 5 ))
demflag=()
[ "$dem" != "none" ] && demflag=(--dem "$dem")
python scripts/run_frame.py --images "$images" --meta "$meta" --map "$maps" "${demflag[@]}" --area-radius 5000 \
    --out "$out" "$@"

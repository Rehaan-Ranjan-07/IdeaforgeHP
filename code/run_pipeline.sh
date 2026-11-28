#!/usr/bin/env bash
# relgap pipeline (whole-area, 5 km): sobel3 CFOG -> coarse rank 1 -> precise check (+-60 m, 11 turns) -> +-250 m re-check ->
# tilt + position refinement; refused if (s1 - s2) / s1 <= 0.227 of the two best coarse scores. No height sweep.
# Usage (from this folder):
#   ./run_pipeline.sh <frames folder> <metadata csv> <map1.tif,map2.tif> <dem folder | none> [out.csv] [extra run_frame.py flags...]
#   e.g. ./run_pipeline.sh frames meta.csv a.tif,b.tif dem pred.csv --map-cache --trace trace.jsonl
#   baseline (RAW-CFOG-like: Sobel 3x3, 16 candidates, refusal off, no height sweep): add  --topk 16 --reject off --height-temps none
set -euo pipefail
export KMP_DUPLICATE_LIB_OK=TRUE        # torch + rasterio load two OpenMP runtimes on the conda env; harmless elsewhere
images=$1; meta=$2; maps=$3; dem=$4; out=${5:-pred.csv}; shift $(( $# < 5 ? $# : 5 ))
demflag=()
[ "$dem" != "none" ] && demflag=(--dem "$dem")
python scripts/run_frame.py --images "$images" --meta "$meta" --map "$maps" "${demflag[@]}" --area-radius 5000 \
    --out "$out" "$@"

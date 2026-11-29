#!/usr/bin/env bash
# Sobel 3 + new preprocessing (Restormer -> MaDCoW -> DEM gate) + optimized CFOG pipeline (--fast all) + TILE refusal rule.
# usage: ./run_tile.sh FRAMES_DIR META_CSV "MAP1.tif,MAP2.tif" DEM_DIR OUT_DIR [extra run_frame.py args, e.g. --n 5]
set -e
export KMP_DUPLICATE_LIB_OK=TRUE
IMG=$1; META=$2; MAPS=$3; DEM=$4; OUT=$5; shift 5 || true
mkdir -p "$OUT"; cd "$(dirname "$0")/code"
python -u scripts/run_frame.py --images "$IMG" --meta "$META" --map "$MAPS" --dem "$DEM" --out "$OUT/pred.csv" --trace "$OUT/trace.jsonl" \
  --area-radius 5000 --edge-ksize 3 --topk 4 --fine-stage rank1 --map-cache --reject tile --height-temps 10,20,30,40,50 \
  --preprocess restormer,madcow,demgate --fast all "$@" 2>&1 | tee "$OUT/run.log"
python scripts/evaluate.py --pred "$OUT/pred.csv" --meta "$META" --reject tile --out-dir "$OUT/evaluation" | tee "$OUT/evaluation.txt" || true

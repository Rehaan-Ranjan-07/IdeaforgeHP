#!/usr/bin/env bash
# Single ad-hoc run (one dataset, one rule). For the full logged job (both pipelines, every dataset, manifest,
# monitoring, report) use vastai/run_all.sh instead (README_VASTAI.md).
# vast.ai run: whole-area (5 km) pipeline with the current defaults (sobel3, top 4, height sweep 10-50 C, tile refusal).
#   cd /workspace/ideaforge_sobel3_top4_tile/code
#   bash vastai/run.sh <images dir> <meta csv> <map1.tif,map2.tif> <dem dir | none> <out dir> [extra run_frame.py flags...]
# e.g.
#   bash vastai/run.sh /workspace/inputs/images ../data/test_sets/smoke_11_frames_first_is_warmup.csv \
#        /workspace/inputs/maps/BAND.base.tif,/workspace/inputs/maps/BAND.base.relief.tif /workspace/inputs/dem_rajasthan \
#        ../run_logs/smoke_vastai
# Extra flags go to scripts/run_frame.py, e.g. --height-temps 20,30  --reject relgap  --n 20  --resume
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 5 ] || { sed -n 2,9p "$0"; exit 1; }
images=$1; meta=$2; maps=$3; dem=$4; out=$5; shift 5
mkdir -p "$out"
demflag=()
[ "$dem" != "none" ] && demflag=(--dem "$dem")
export KMP_DUPLICATE_LIB_OK=TRUE
python scripts/run_frame.py --images "$images" --meta "$meta" --map "$maps" "${demflag[@]}" --area-radius 5000 \
    --out "$out/pred.csv" --resume "$@" 2>&1 | tee -a "$out/run.log"
if python -c "import pandas as p, sys; sys.exit(0 if 'lat_gtruth' in p.read_csv('$meta', nrows=1) else 1)"; then
    python scripts/evaluate.py --pred "$out/pred.csv" --meta "$meta" --out-dir "$out/evaluation" | tee "$out/evaluation.txt"
fi

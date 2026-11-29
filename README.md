# ideaforge_sobel3_tile_fast

Whole pipeline, Sobel 3x3 CFOG, **tile refusal rule** (answer iff >= 4 of 9 tiles within 2 sigma), new pre-processing
(Restormer v2 -> MaDCoW-rect + Wallis -> DEM 2 height gate), rank-1 fine stage, height sweep 10-50 C, and the speed
optimizations (`--fast all`, default). Run: `./run_tile.sh FRAMES META "MAP1.tif,MAP2.tif" DEM_DIR OUT_DIR`.
Needs `code/requirements.txt` (a CUDA GPU for speed; `--map-cache` needs the hashed map copies, build them with
`code/scripts/build_map_cache.py` or drop the flag in `run_tile.sh`). Optimization flags and what each does: `README_FAST.md`.
Rajasthan 290 result of this code: score 0.820 answering every frame, 0.847 with the tile rule, 1.75 s/frame end to end (previous 3.36 s).
Only the tile rule is intended; the relgap/absgap options are still in `run_frame.py` but were not tested for this package.

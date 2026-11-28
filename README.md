# IdeaForge HP: relgap pipeline (thermal drone frame → map position)

The pipeline finds where a downward-looking thermal drone frame was taken, by matching it against a satellite
orthomosaic over a whole search area. The start point can be up to 5 km off.

- **Matching:** CFOG edge-direction features (Sobel 3×3).
- **Decision to answer:** the **relative gap** of the two best coarse scores. If (s1 − s2)/s1 ≤ 0.227, the frame is
  refused instead of risking a confidently wrong answer.

Everything runs from each frame's own metadata row plus the map, and the DEM when available. There is no learned
calibration and nothing is shared between frames.

## Pipeline

```
frame + metadata ──► undistort & flatten to north-up nadir view (yaw / pitch / roll, height above DEM ground)
                 ──► coarse search: CFOG FFT correlation over start ± 5 km, 9 turns, up to 4 height bands
                 ──► refusal statistic relgap = (s1 − s2) / s1 of the two best coarse peaks   (≤ 0.227 → refused)
                 ──► winner = coarse rank 1 (no re-ranking)
                 ──► precise check of the winner: ±60 m window, 11 turns (−10…10° in 2° steps), photo resolution
                 ──► ±250 m re-check around it: moves only to a higher-scoring spot that passes score ≥ 0.10 + crop test
                 ──► tilt + position refinement from block matches with DEM terrain
                 ──► answer (refused frames still log the would-be answer)
```

| Step | Settings | Code |
|---|---|---|
| Flatten | camera from metadata (`cam_fx/fy/cx/cy`, `cam_k1..p2`), mounting `R_BC_PS`, ≤ 60° off nadir | `ppt/photo/`, `ppt/search/area.py: flatten` |
| Coarse search | square start ± 5 km; coarse pixel ≈ (2R + footprint)/5000; 9 turns −12…12° | `ppt/search/area.py: area_coarse` |
| Refusal | relgap ≤ 0.227 (Youden's J on Rajasthan 182, applied unchanged elsewhere) | `ppt/search/reject.py` |
| Fine stage | rank 1 → ±60 m precise check → ±250 m guarded re-check → tilt / position refinement | `ppt/search/area.py: area_fine(winner="rank1")` |
| Map reading | full resolution, or **hashed map cache** (`--map-cache`: ×2/×4/×8 copies, SHA-256 checked at start) | `ppt/maps/geo.py`, `ppt/maps/cache.py` |
| Scoring | σ = √(8² + (3·max(alt,100)/fx)²); ≤ 1/2/4/8σ → +10/+6/+3/0, > 8σ → −20, refused → 0 | `ppt/scoring.py` |

Why these settings: [`design_decisions/fine_stage_settings.md`](design_decisions/fine_stage_settings.md) covers the
rank-1 winner, the 60 m window, the 11 turns, the re-check without margin and the map cache.
[`design_decisions/rejection_rule_record.md`](design_decisions/rejection_rule_record.md) covers how 0.227 was chosen.
The hand-set constants (score bar 0.10, crop limit, ±250 m, refinement limits) were derived on Rajasthan only and
transferred unchanged to Changsha and the Netherlands.

## Repository layout

```
code/
  ppt/                 the package: photo (camera, flattening, refinement), maps (map reader, map cache, DEM),
                       matching (CFOG, FFT correlation), search (coarse / fine / refusal / locator), scoring
  scripts/             run_frame.py (main entry), evaluate.py, sigma_table.py, build_map_cache.py, analysis scripts
  tests/               pytest suite (synthetic scenes; CUDA tests skip without a GPU)
  tools/               verify_edge.py (CFOG kernel check against the reference)
  vastai/              cloud runner with full observability (README_VASTAI.md)
  run_pipeline.sh/.ps1 one-command presets
data/test_sets/        metadata CSVs of the test sets (frames, maps and DEM are NOT in the repository)
run_logs/              logs of the relgap runs (see run_logs/README.md)
design_decisions/      reports behind every setting
```

## Install

Python 3.11. Whole-area mode wants torch with CUDA; without CUDA the same code runs on the CPU, several times slower.

```bash
pip install -r code/requirements.txt      # on Windows install rasterio / pyproj from conda if pip is blocked
cd code && python -m pytest tests -q
```

On some conda environments torch and rasterio load two OpenMP runtimes. The scripts set `KMP_DUPLICATE_LIB_OK=TRUE`
for this, as the project always has.

## Usage

```bash
cd code
# optional, once per map (CPU): hashed pre-shrunk copies for faster map reading
python scripts/build_map_cache.py --map map1.tif,map2.tif

python scripts/run_frame.py --images <frames dir> --meta ../data/test_sets/rajasthan_290_frames_500_2000m.csv \
    --map map1.tif,map2.tif --dem <dem dir> --area-radius 5000 \
    --map-cache --trace trace.jsonl --out pred.csv --resume

python scripts/evaluate.py --pred pred.csv --meta ../data/test_sets/rajasthan_290_frames_500_2000m.csv \
    --reject relgap --out-dir evaluation
```

- **Defaults:** `--reject relgap` (threshold 0.197), `--fine-stage rank1`, no height sweep, Sobel 3×3, top 4 coarse
  peaks logged.
- **`pred.csv`:** one row per frame: status (`ok` / `refused` / `no_match`), answer, would-be answer, relgap,
  re-check and refinement details, timings, and every coarse peak.
- **`--trace`:** one JSON line per frame with every stage.

Other refusal rules stay available: `--reject tile` (tile consensus; use with `--height-temps 10,20,30,40,50`),
`absgap`, `off`.

## Results so far (logged runs, `run_logs/`)

These runs used the **settings of their date**, not exactly today's code. Score = points / (10 × frames).

| Run | Settings | Answer every frame | With relgap ≤ 0.227 |
|---|---|---|---|
| Rajasthan 182 (800–2000 m) | sobel5, top-4 chooser, old fine stage | 0.404 (26 wrong) | **0.536** (0 wrong, 59 refused) |
| Rajasthan 108 (500–800 m) | same | 0.753 (4 wrong) | 0.753 (4 wrong, 0 refused) |
| Changsha 360 (synthetic) | same, no DEM | −0.006 | 0.377 (38 wrong answered, 103 refused) |
| Smoke, 1 frame (2026-11-28) | **current code**, CPU, full read vs map cache | 1.0 / 1.0 | answer moved 0.85 m with the cache |

From the same logs, answering coarse rank 1 instead of the old top-4 chooser would have given 0.418 / 0.789 / 0.657 on
the three sets. It loses precision at height (Rajasthan 182) and removes the chooser's confident wrong answers
(Changsha). That analysis is why the current fine stage keeps rank 1 and only refines around it
(`design_decisions/fine_stage_settings.md` §5–6). **The current code has not had a full run yet.** `code/vastai/` is
ready for one.

## Cloud runs

`code/vastai/` runs the relgap pipeline on Rajasthan 290, Changsha 360, Rajasthan 178 and Rajasthan 32. Each run logs:

- a manifest of code, library and data hashes;
- `pred.csv` and a per-frame trace;
- GPU / host samples;
- evaluation tables and a `REPORT.md`.

Data zips are checked by SHA-256 before use. See [`code/vastai/README_VASTAI.md`](code/vastai/README_VASTAI.md).

## Data

The frames, satellite maps, DEM tiles and map caches are not in this repository. The maps and frames are organiser
data for competition use, and they are several GB. `data/test_sets/` holds the metadata CSVs the runs use.

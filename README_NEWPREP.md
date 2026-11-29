# ideaforge_newprep: the pipeline with the NEW pre-processing (29 Nov 2026)

A copy of `ideaforge_vastai/code` (the original folder was not touched) with the pre-processing changed to
**Restormer v2 -> MaDCoW-rect (+ Wallis) -> DEM 2 height gate**. Everything after pre-processing is the original pipeline
(PPT flattening with the raw camera model, CFOG Sobel 3, coarse search, rank-1 fine stage, +-250 m re-check, refinement,
height sweep, tile / relgap refusal).

## Run
From `code/` (same arguments as before, plus `--preprocess`):
```
export KMP_DUPLICATE_LIB_OK=TRUE
python scripts/run_frame.py --images <frames> --meta <csv> --map <map(s)> --dem <dem dir> --area-radius 5000 \
   --edge-ksize 3 --topk 4 --fine-stage rank1 --map-cache --reject tile --height-temps 10,20,30,40,50 --out pred.csv
```
`--preprocess` is a comma list, default `restormer,madcow,demgate`; `none` = the original pre-processing exactly
(checked: 6 frames, 0.0 m difference to the original code). Single steps give ablations, e.g. `--preprocess restormer`,
`--preprocess madcow`, `--preprocess demgate`, `--preprocess restormer,madcow`. `vastai/run_all.py` is unchanged and
therefore runs with the new pre-processing by default.

## What each step does
| Step | Where | What |
|---|---|---|
| restormer | `ppt/preprocess/thermal_prep.py`, `restormer_arch.py`, `weights/` | day/night, devignette (stored vignette maps), destripe, Restormer (1 channel), on the raw 320 x 256 grid; output shifted to be > 0 |
| madcow | `ppt/preprocess/__init__.py`, `tirpp/` | robust normalise 0.1-99.9 %, MaDCoW-rect warp, adaptive Wallis; then the frame is mapped back onto the raw sensor grid with the inverse of MaDCoW's own warp (`nadir_invert.py`), so the pipeline flattens it with the raw camera model (geometry unchanged, MaDCoW supplies pixel values; nadir.py's design). uint16, 0 = no data (~98 % valid) |
| demgate | `ppt/maps/dem_gate.py`, `Locator.height_fn` | h = alt - w * dz instead of alt - dz; w = max(clip((alt-400)/400), clip((abs(dz)-12)/12)), e = 6 m DSM, take-off height from the metadata |

## Changes against the original code (everything else is byte-identical apart from line endings)
- `scripts/run_frame.py`: `--preprocess`; the frame goes through `Preprocessor` before `loc.locate`.
- `ppt/search/locate.py`: `Locator(dem_gate=...)`; `height_fn` uses the gate when it is on.
- New: `ppt/preprocess/` (from Restormer v2.zip and madcow_saved_maps.zip), `ppt/maps/dem_gate.py` (DemGate from DEM 2.zip, RampDemGate from `dem_block.py`, verbatim), `tests/test_preprocess.py`.
- `thermal_prep.py`: package-relative import; checkpoint is loaded with `weights_only=True` (the package's loader used `False` = arbitrary pickle).

## Not included
DEM 2's per-cell terrain ortho and second pass (the pipeline flattens each candidate on one plane). MaDCoW's frame is resampled
twice (inverse map, then the pipeline's remap).

## Checks
`python -m pytest tests -q` -> 66 passed (62 original + 4 new). Rajasthan 290, Sobel 3, 29 Nov 2026 (full results in `ALL_RESULTS.md` of the
shared bundle): tile 0.683 -> 0.820 answering every frame, 0.814 -> 0.853 as output; relgap 0.630 -> 0.768 / 0.673 -> 0.741.
Needs the same environment as the original (`code/requirements.txt`) and a GPU for Restormer / MaDCoW speed (works on CPU, slower).

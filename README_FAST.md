# ideaforge_newprep_fast: the new-preprocessing pipeline with speed optimizations (29 Nov 2026)

Copy of `new_preprocess_pipeline/ideaforge_newprep` (Restormer -> MaDCoW -> DEM gate, Sobel 3 CFOG, rank-1 fine stage, height sweep,
tile refusal). **No original folder was changed.** `code_baseline_ref/` is an untouched copy of the starting code (used for the
equivalence reference). All optimizations are in `code/` behind `--fast` (default `none` = the original behaviour).

`--fast none | exact | all | flag,flag,...` (a leading `-` removes a flag). Flags (`code/ppt/fast.py`):

| Flag | What | Where |
|---|---|---|
| `sweep_refine_winner` | height sweep: tilt refinement only for the winning temperature | `search/locate.py _height_sweep`, `search/pipeline.py finish_from_state` |
| `sweep_hill` | height sweep: 20 C, then 10 and 30; 40 only if 30 beats 20; 50 only if 40 beats 30 | `locate.py` |
| `sweep_narrow` | height sweep: only the found turn +-2 deg instead of the 11-turn walk | `locate.py` |
| `reuse_refine` | refinement + crop test reuse the precise check's map window and features (no re-read) | `search/area.py area_fine`, `pipeline.py` |
| `tile_reanchor` | tile votes reuse the sweep winner's position and turn (no new precise check) | `search/tiles.py`, `locate.py` |
| `batch_tiles` | the 9 tile votes in one batched FFT | `matching/dense.py match_masks`, `tiles.py` |
| `coarse_gpu` | coarse templates built on the GPU in one batch per height band (features, zero-mean, energy stay on the GPU, torch.nanquantile for the stretch), no per-template syncs, three inverse FFTs batched | `search/area.py templates_gpu, score_map_gpu_t, cfog_batch_t` |
| `prefetch` | frame k+1 is read + pre-processed (Restormer, MaDCoW) in a thread while the GPU matches frame k | `scripts/run_frame.py` |

Extra output columns: `t_prep` (preprocessing time of the frame), `t_prep_wait` (time the main loop waited for it), `fast`,
`height_nevals` (temperatures actually tried); `wall_s` = wait for the frame + localization.

## Not implemented (asked for in the plan)
Batching the 11 turns of a precise check, batching the 36 refinement blocks, `cv2.warpAffine` -> `grid_sample`, and `torch.quantile`
outside the coarse templates (the fine-stage CFOG still uses the numpy percentile). Only the tile votes and the coarse templates were batched.

## Check scripts
`run_fast.sh OUT tile|relgap FLAGS [META]` runs one config; `code/scripts/equiv_check.py REF.csv NEW.csv` compares answers;
`tools/profile_frames.py` profiles a few frames; `run_rajasthan290_tile.sh` is the full test. Equivalence subset: `equiv_subset_12.csv`
(13 frames spread over 510-1974 m; reference answers `results/equiv_ref/`).

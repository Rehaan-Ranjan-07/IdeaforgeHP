# Changes to the finalised preprocessing (everything else is byte-identical to the delivered folder)

1. `dem_block.py`: `invert_map(..., tol=INVERT_TOL_PX)` with `INVERT_TOL_PX = 0.05` (was procmap's default 0.01).
   With OpenCV 4.x (the D environment uses 4.10) only 25 % of sensor pixels pass at 0.01 px and the ortho comes out
   ~1 % valid on every real frame (measured on Dahisar and Pokaran frames, both branches). At 0.05 px 98 % pass on
   OpenCV 4.10 and 5.x alike. Approved 5 Dec 2026.
2. `main.py`: `Preprocessor.process(raw16, meta, window=None, gsd=None, anchor=None)` passes the three optional
   arguments to `DemBlock.process` so a pipeline can ask for its own output grid (D's 320 x 320 window) and DEM anchor
   (the search centre). With the defaults (None) the result is unchanged.

## 6 Dec 2026: CLAHE (new delivery `final_preprocess_pipeline`, source package `code.tar` of 6 Dec)
- Taken unchanged from the new delivery: `tirpp/enhance.py` (mask-aware `clahe` that fills outside the mask with the nearest valid value
  via `scipy.ndimage.distance_transform_edt`, no `denoise.fill_invalid`) and, in `main.py`, CLAHE after Restormer + MaDCoW
  (`clahe_after=True`, clip 2.0, blend 1.0, extra output `ortho_clahe`). The source package had already ported it into the patched
  `main.py` (point 2); that file is copied as is (only the first docstring line differs, as before).
- The 0.05 px inverse-map fix (point 1) is still applied.
- Use in F'' (low_alt 2.2.0, `prep_v2.GEOLOC_PREP_FINAL_FRAME=clahe`, the default): the final image after CLAHE is D's frame for both
  retrieval and matching; B's back-end receives D's match frame, so it sees it too. `GEOLOC_PREP_FINAL_FRAME=plain` = the 5 Dec F''.

## low_alt 4.0.0 (6 Dec 2026): fixed order Restormer -> MaDCoW -> DEM (no 500 m switch), no CLAHE
- `main.py`: `Preprocessor(..., order="restormer_first", ...)` replaces `alt_threshold=500.0` (CLI `--order` replaces `--alt-threshold`).
  restormer_first (default) = the old low branch for every frame: sensor fix -> Restormer -> MaDCoW + Wallis -> CLAHE -> DEM.
  madcow_first = the old high branch. `branch` in the output and the log keeps its values ("low" / "high") and now names the order.
- `main.py`: CLAHE removed (user decision): no `clahe_after` / `clahe_clip` / `clahe_blend` arguments, no `ortho_clahe` output, no CLI
  `--no-clahe` / `--clahe-clip` / `--clahe-blend`, no `ortho_clahe/` folder. `tirpp/enhance.py` is unchanged (its `clahe` is unused).

## low_alt 3.0.0 (6 Dec 2026): Wallis inside the MaDCoW step, CLAHE last (final order)
- `main.py` `pixels()`: high branch: Wallis right after the MaDCoW warp, before Restormer (MaDCoW + Wallis -> Restormer); low branch unchanged
  (Restormer -> MaDCoW, then Wallis). CLAHE is applied to the Wallis output in both (was: to the plain frame, side by side with Wallis).
  So low: Restormer -> MaDCoW + Wallis -> CLAHE; high: MaDCoW + Wallis -> Restormer -> CLAHE. `ortho_clahe` (D's frame) changes for every frame.

## low_alt 2.5.0 (6 Dec 2026): DIS fallback when MaDCoW's warp map is unusable
- New file `map_recover.py`: `init_map` (OpenCV undistort at alpha 0 / 0.5 / 1 + ECC affine) and `refine_map` (DIS optical flow), copied
  verbatim from `newprep/nadir.py`, plus `maps_or_recover(mx, my, frame, raw, meta, valid)`.
- `main.py`: `process()` passes `maps_or_recover(W.map_x, W.map_y, ...)` to `DemBlock.process` instead of `(W.map_x, W.map_y)`. When MaDCoW's
  map exists with the right shape and is finite on at least half of the valid area (every frame so far), it is returned unchanged and the
  output is bit-identical (checked on Dahisar frames). Otherwise the map is recovered from the warped frame and the raw frame; if the
  recovery's NCC is below 0.5 the frame raises (pipeline: no_match) instead of using a wrong map. `pixels()` also returns `raw`.
  The output dict gains `map_source` ("saved" | "recovered").

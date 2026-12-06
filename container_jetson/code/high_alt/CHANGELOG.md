# high_alt changelog

One entry per version: what changed, whether answers changed, and how that was checked.
Versioning rules: `high_alt/__init__.py`.

## 11.0.0 (2026-12-06): image preprocessing MaDCoW -> Restormer -> DEM for every frame, no CLAHE

MAJOR: answers change on purpose for every frame. `image_proc` 10.0.0 -> 11.0.0; `high_alt` 10.1.0 -> 11.0.0. Two user decisions (6 Dec):
1. Fixed order: sensor fix -> MaDCoW + Wallis -> Restormer, then the DEM gate (Locator), for every frame. Up to 10.1.0 `image_proc.Preprocessor`
   took Restormer first below 500 m and for a frame without a usable `alt`.
   `Preprocessor(steps, weights_dir, order="madcow_first", high_sensor_fix=True)` replaces `alt_threshold=500.0`; `_high()` no longer reads
   `alt`. `order="restormer_first"` keeps the old low order selectable; an unknown order raises. Frames the router sends here with an `alt`
   (all >= 750 m) already took MaDCoW first; only a frame without a usable `alt` (router fallback) changes order.
2. CLAHE removed: the frame after Wallis (and Restormer) is mapped back to the sensor grid with no CLAHE. `HIGH_ALT_CONTRAST` and
   `image_proc.CONTRAST` are gone (an exported `HIGH_ALT_CONTRAST` is now ignored). `tirpp/enhance.clahe` stays, unused.
Map preprocessing and FORMAT_VERSION unchanged. Not measured on the dev set or the Jetson.
Tests: `tests/high_alt/test_preprocess.py::test_fixed_order_madcow_first` (replaces `test_altitude_switched_order`);
`tests/high_alt/test_no_clahe.py` (replaces `test_clahe.py`): CLAHE never runs, Wallis runs, step order at 150 m and 1400 m (MaDCoW first)
and with `order="restormer_first"`.

## 10.1.0 (2026-12-06): map files with the same name in different sub-folders get their own artefacts

`map_prep` 8.1.0, `runner` 7.4.1 (`serve` 7.3.1); `high_alt` 10.0.0 -> 10.1.0. **Answers unchanged** for a flat map folder (the file names
of every artefact are the same as before, so an existing `/data/preprocess` stays valid: no FORMAT_VERSION / CACHE_VERSION change).
A map delivered as one folder per scene, each holding `BAND.tif` (Pokhran: 7 folders), was refused by `prepare.run` ("two maps would share
the cache / base-copy name 'BAND.base'"), so `code/preprocess` failed for high_alt, serve did not load it and every frame >= 750 m answered
no_match. Such a map now prepares and loads.
- `map_prep/prepare.py`: `artefact_name(rel)` names a map's artefacts from its path relative to the map folder: the stem for a file at the
  top (the old name), else sub-folders and stem joined by `__` (`268234931/BAND.tif` -> `maps/268234931__BAND.base.tif`, cache
  `268234931__BAND.base.x2.tif` ...). `cache_name(rel, base_copy)` gives each map's cache name; `run()` names base copies and caches with
  it, `load_manifest()` returns the same names for serve (`cache_names`, from the manifest's `source` of each map). Scene order unchanged.
  Only a collision the names cannot separate is still refused (for example `a__BAND.tif` beside `a/BAND.tif`, or `x.tif` beside `x.tiff`).
- `map_prep/cache.py`: `set_cache_root(root, names=None)`: `paths_for` uses the name given for a map file, else its stem as before.
- `runner/serve.py` and `prepare.ensure_prepared`: the cache root is set with the manifest's `cache_names`, so serve looks the cache up
  under the names the preprocessing wrote.
- Tests: `tests/high_alt/test_map_names.py` (nested `<scene>/BAND.tif` layout at 0.28 m (base copy) and 0.56 m (as is): prepares,
  `ensure_prepared(verify=True, check_hashes=True)` accepts it, each scene's base copy and x2 copy hold its own pixels; a flat folder keeps
  the 8.0.0 file names; a real collision is still refused). Full `tests/high_alt` on CPU (x86 docker `geoloc-dev:cpu`, Python 3.10,
  numpy 1.26.4, rasterio 1.4.4): 169 passed, 7 skipped (CUDA / optional packages), 1 xfailed; unmodified main: 165 passed, same skips.
  Not run on the Jetson or on a real nested map.

## 10.0.0 (2026-12-06): Wallis inside the MaDCoW step, CLAHE last (final order, as low_alt 3.0.0)

MAJOR: answers change on purpose. Replaces 9.0.0's CLAHE -> Wallis; includes 9.1.0 below. Final order (user decision, 6 Dec), the same in low_alt 3.0.0:
alt < 500 m: sensor fix -> Restormer -> MaDCoW + Wallis -> CLAHE; alt >= 500 m: sensor fix -> MaDCoW + Wallis -> Restormer -> CLAHE.
`HIGH_ALT_CONTRAST=wallis` drops CLAHE (Wallis stays with MaDCoW). Tests: `tests/high_alt/test_clahe.py` (call order in both altitude orders with the
repo Restormer weights). Not re-scored; the 9.0.0 measurements below are for the old order. Confidence calibration still to be re-checked under CLAHE.

## 9.1.0 (2026-12-06): map cache x2..x16, coarse map features per frame, 30 s frame limit

`map_prep` 8.0.0, `runner` 7.4.0; `high_alt` 9.0.0 -> 9.1.0 (on top of 9.0.0's CLAHE -> Wallis chain, untouched). **Answers change** (different map windows and coarse features); high_alt was not re-scored on a dev set when this entry was written.
- `map_prep/cache.py`: `LEVELS = (2, 4, 8, 10, 12, 14, 16)`, `CACHE_VERSION = 2` (code_v11_prepalt_maplevels' cache; x10..x16 = 5.6..9.0 m at 0.56 m, for
  windows of flights up to 3000 m). The build strip is the lcm of the levels (1680 rows), not the largest level, so every strip holds whole cells of every level.
  `map_prep.FORMAT_VERSION` 2 -> 3: a /data/preprocess made by 7.x (x2/x4/x8) is refused at serve start ("run code/preprocess"); rerun `code/preprocess`.
- `runner/serve.py`: `coarse_precomputed` is **False** by default again, so the coarse search computes the map features per frame (reads the +-5 km window,
  `cfog_torch`). `coarse_feat/` is neither loaded nor required (preprocess already builds it only with `build_coarse=True`, default False).
  `HIGH_ALT_SETTINGS_JSON='{"coarse_precomputed": true}'` brings back 7.2.0's behaviour for a dev run.
- `runner/serve.py`: `frame_time_limit_s` 25.0 -> 30.0 (the protocol's limit per row; the Locator checks it between stages, so a frame can still end later than 30 s).
  `Locator`'s own default stays 25.0.

## 9.0.0 (2026-12-06): CLAHE is its own step before Wallis (Wallis runs again), CLAHE still ON by default

MAJOR: answers change on purpose for every frame (the versioning rule in `high_alt/__init__.py`). `image_proc` 9.0.0; `high_alt` 8.1.0 -> 9.0.0.
Corrects image_proc 8.1.0 below, where CLAHE REPLACED Wallis: CLAHE and Wallis are different steps and both belong in the chain.

- `image_proc.Preprocessor`: after Restormer + MaDCoW the frame goes through CLAHE (clip 2.0, 8 x 8 tiles, blend 1.0, mask-aware; unchanged call from 8.1.0)
  and THEN the adaptive Wallis, which now always runs. alt < 500 m: sensor fix -> Restormer -> MaDCoW -> CLAHE -> Wallis; alt >= 500 m: sensor fix -> MaDCoW ->
  Restormer -> CLAHE -> Wallis; then the same map back onto the raw grid (DIS fallback of 8.1.0 untouched).
- Switch unchanged: `HIGH_ALT_CONTRAST=clahe` (default) = CLAHE then Wallis; `HIGH_ALT_CONTRAST=wallis` = Wallis only (8.0.0's contrast step; the code path of 8.1.0's `wallis` setting, unchanged).
  Nothing in serve, `enhance.py`, `map_recover.py` or low_alt changes.
- Tests: `tests/high_alt/test_clahe.py` (6 cases: the default, the order CLAHE -> Wallis and Wallis alone with the switch, `clahe(valid)`, the frame changes but not the
  valid area, both altitude orders with the repo Restormer weights).
- Checks: full `tests/high_alt` on CPU (x86, Python 3.14, numpy 2.4.6, torch 2.14; not the target stack): see the numbers in the commit message; the 6 failing
  `test_madcow_np.py` bit-exact-vs-torch tests fail the same way on unmodified main on this machine (platform numerics, unrelated).
- Measured (x86, RTX 5060, the `final_highalt` v4 package: same chain without the DIS fallback; NOT the Jetson, NOT through serve): 36 dev_pokhran frames (6 random per altitude band,
  seed 0, run_tile.sh's whole-area settings, which serve mirrors): score 0.767 with CLAHE then Wallis, 0.744 with CLAHE replacing Wallis (the 8.1.0 chain), 0.742 with Wallis only;
  against Wallis only: 3 frames closer (6 -> 10 points, 286 / 913 / 1136 m), 1 farther (2007 m, 6 -> 3), the one wrong answer (2016 m) wrong in all three, no refusal changes,
  latency 2.16 s vs 2.20 s mean. **36 frames show the step runs at every altitude and the direction is not bad; they do not show CLAHE is better.** NOT measured: the full 500 Pokhran
  frames, other datasets, the Jetson, serve end to end.
- Risks: answers move on every frame; the confidence calibration (`CONFIDENCE.md`) was audited with Wallis only (the tile consensus can shift under CLAHE): re-check it on a CLAHE run.
  Roll back with `HIGH_ALT_CONTRAST=wallis` (no code change).

## image_proc 8.1.0 (2026-12-06): CLAHE at all altitudes; DIS fallback for a missing MaDCoW map

- After Restormer + MaDCoW the contrast step is now CLAHE (clip 2.0, 8 x 8 tiles, blend 1.0, as low_alt's finalised preprocessing) instead of
  the adaptive Wallis, so CLAHE is on at every altitude. `HIGH_ALT_CONTRAST=wallis` restores 8.0.0. `tirpp/enhance.clahe(valid=...)` fills outside
  the mask with the nearest valid value (final_prep's version) instead of raising. Same valid area as Wallis on Dahisar frames, ~1.6-2x the std.
  **Answers change** (different pixel values); high_alt was not re-scored with CLAHE.
- `image_proc/map_recover.py` (= low_alt's `final_prep/map_recover.py`): if MaDCoW's warp map is missing or unusable it is recovered with DIS
  optical flow (`newprep/nadir.py`); NCC < 0.5 refuses the frame. Median error ~0.2 px on 11 Dahisar frames, the one failure was refused.

## 8.1.0 (2026-12-06): final_highalt v2 confidence score, OFF by default

Source: `surefinal_highalt.zip` (`final_highalt` v2, 6 Dec). Compared file by file with the `final_highalt` package reviewed below: the only
changes are the confidence score (`ppt/search/confidence.py`, `tests/test_confidence.py`, `tools/confidence_audit.py`, `CONFIDENCE.md`, the
`confidence` column in `scripts/run_frame.py` and a calibration section in `scripts/evaluate.py`). Search, matching, map, photo and preprocessing
code are byte-identical to the previous package, so nothing else moves.

- `runner/confidence.py`: the source module, only the two path mentions in its docstring changed. `of_values(tile_cons, answer_rank)` =
  clip(tile_cons, 0.02, 0.99), at most 0.5 for an answer from coarse rank 2..topk (cand_fallback, on in serve's SETTINGS since the entry below); P(answer within 2 PS
  sigma). Calibration and its limits: `high_alt/CONFIDENCE.md` (the package's CONFIDENCE.md).
- `runner/serve.py` 7.3.0: setting `confidence`, **False by default**; `HIGH_ALT_CONF=1` turns it on (0 forces it off, anything else raises at
  load). Off: the RESULT confidence is 7.2.0's (tile_cons clipped to [0, 1]). On: `confidence.of_values`. `load()` logs which one is used.
  Answers and refusals never change: the number only follows `match` and the harness does not score it.
- Not ported: `scripts/run_frame.py` / `scripts/evaluate.py` changes and `tools/confidence_audit.py` (serve replaces run_frame.py here and
  evaluate.py was never ported; the audit imports evaluate.py). Re-run the audit from the package on new labelled runs.
- Checks: `tests/high_alt/test_confidence.py` (the package's 7 tests, all pass; plus default off, `HIGH_ALT_CONF`, off = 7.2.0's value,
  on = `of_values`); full `tests/high_alt` on CPU.

## Unreleased (2026-12-06): cand_fallback on in serve

`runner/serve.py` SETTINGS `fast` is now `"all,-prefetch,cand_fallback"` (was `"all,-prefetch"`). When the tile vote refuses coarse rank 1,
ranks 2..topk (topk 4) get the same chain in coarse order and the first that passes is answered (`decided_by=fallback_rank<k>`), with the
existing bars `fallback_thr` None (= the 5/9 tile bar), `fallback_min_score` 0.10. Frames that rank 1 answers are unchanged; previously
refused frames may now get an answer and take longer (still inside `frame_time_limit_s` 25 s: the fallback loop does not start once the
frame is late or timed out). `fallback_quick_vote` stays off. Not yet re-run on the Jetson dev sets. Checks: `tests/high_alt/test_cache_fallback.py`.

## Unreleased (2026-12-06): serve never builds the map artefacts

`map_prep.prepare.ensure_prepared` (serve start-up) uses `/data/preprocess` only (end-term guidelines 1.1 / 1.3: the containers load
what `code/preprocess` wrote): a manifest of this FORMAT_VERSION for exactly the current maps, every map copy and the cache folder, then
`cache.verify`. Missing or not matching -> RuntimeError ("Serve does not build them: run code/preprocess"), nothing written; `pipeline_high`
answers no_match for every high-altitude frame. Before, it rebuilt the map into `/tmp` at start-up. `GEOLOC_PREP_AT_SERVE=1` (local tests
only) restores that fallback. The precomputed coarse features stay optional. Checks: `tests/high_alt/test_serve_assets.py` (4).

## Unreleased (2026-12-06): neuron-pruned Restormer is the default checkpoint; the loader takes the original or a pruned file

`models/high_alt/weights/restormer_thermal_merged.pth` is now the pruned model (same file name, so no path changes): 3,105 of 19,896 GDFN hidden
neurons removed (35 of the 44 blocks get a narrower feed-forward layer; all blocks are kept), repaired block by block against the unpruned
model's output. Parameters 26.1 M -> 23.0 M, 193.4 -> 183.7 GMACs at 256x320 (5.0 % fewer). Answers are NOT bit-identical to 8.0.0: on 300 held-out
frames the pruned output is 61.1 dB PSNR (p5 54.8, min 49.4) from the unpruned output; geolocation answers were not re-run. Speed: about 3 % faster
on a data-centre GPU at 256x320 (fp32 334 -> 324 ms, fp16 192 -> 187 ms); not measured on the Jetson. No version number is bumped here.
SHA-256 of the file `3ae8c1d16c9a1230700fd13d46db67c8cc927b1fb8be06cffaaca74233d15f0d` (unpruned original `9ce6941ddf3208d21709c07dc0ab65a3c25d61044828df061e8af4256c2894dd`).

Loader (`image_proc/restormer_arch.py`, same edit in the two `low_alt/third_party` copies): `Restormer(..., hid=None)` takes an optional
per-block GDFN hidden width (`{"stage.i": width}`), `hid=None` is the original shape. `load_restormer(path, weights_only=False)` loads strictly;
the widths of a pruned model come from `ck["hid"]` inside the .pth (this file), else `"hid"` in `<ckpt>.json` beside it, else the original model.
`slice_state_dict(sd, keep)` cuts kept neurons out of a state dict. `ThermalPrep` in `image_proc`, `final_prep` and `newprep` loads through it;
`low_alt/prep_v2.py` also links the `.json` beside a checkpoint. Checked: the unpruned weights give bit-identical output with the old and the
new code; `tests/high_alt/test_restormer_pruned.py` (all three copies); `tests/high_alt/test_preprocess.py` passes with the pruned file.
`low_alt` reads its own copy (`models/low_alt/thermal/restormer_thermal_merged.pth`, not in the repo): deploy the same file there.

## Unreleased (2026-12-06): final_highalt reviewed, no pipeline change; map_preprocessing tool added

`final_highalt` (the final high-alt package) differs from `code_v9_prepalt` only in its preprocessing wrapper; the search, matching,
map and photo code and the tests are byte-identical to what 8.0.0 ported. Nothing in `code/` changes:
- Its per-calibration MaDCoW warper reuse saves nothing here: `madcow_np` (always used) already shares the per-camera geometry
  through `_GeomCache` (7.1.0); measured ~0 ms per frame (x86). Only `HIGH_ALT_MADCOW=torch` would gain (~54 ms).
- Not ported either: the optional `clahe` step (no measurements), `torch.load(weights_only=False)` (not needed; loosens loading),
  the `out[~mask] = 0` after Wallis (a no-op: `adaptive_wallis` already zeroes outside the mask).
- `final_highalt/map_preprocessing_v11` is in `container_jetson/tools/map_preprocessing/` (DEM download into `models/dem`, map
  cache through this pipeline's `map_prep.cache`, version 1); see its README. Not part of `code/`.

## 8.0.0 (2026-12-05): altitude-switched preprocessing order (code_v9_prepalt), on by default

MAJOR: answers change on purpose for every frame with `alt >= 500 m` (the versioning rule in `high_alt/__init__.py`). Below 500 m, or
with no usable `alt`, the order is the old one and the result is identical. Ported from `code_v9_prepalt` (`ppt/preprocess/`), whose
`Preprocessor.__call__` and `thermal_prep.py` the port matches line for line apart from the import paths; `serve.py` is unchanged.

- `image_proc.Preprocessor(steps, weights_dir, alt_threshold=500.0, high_sensor_fix=True)`:
  - alt < 500 m: sensor fix -> Restormer -> MaDCoW -> Wallis (7.x order);
  - alt >= 500 m: sensor fix (devignette + destripe on the raw grid) -> MaDCoW -> Restormer on the warped frame, with the warp's
    validity mask -> Wallis. The MaDCoW implementation switch (7.1.0) applies in both orders.
  - `alt_threshold=0` / `None` restores the old order for every frame.
- `image_proc/thermal_prep.py`: devignette / destripe raise on input that is not the raw grid, `restore(valid=, keep=)`, `day_night`
  returns `(label, range)`, torch is imported lazily.
- Test `test_altitude_switched_order` (the old order below the threshold is bit-identical to `alt_threshold=None`).

Checked on the Jetson (Orin Nano, 2026-12-05, 50 dev frames >= 500 m with 5 km offsets, current main vs this change, same preprocess
and flags; logs in docs/bench_results/nano_2026-12-05/): `tests/high_alt` 119 passed, 1 skipped, 1 xfailed. All 50 frames: accuracy
0.818 -> 0.798 (one new false accept: a 2009 m frame main refused, tile_cons 0.429, is answered 3.6 km off because a different
height hypothesis reaches tile_cons 0.625 >= the 0.556 refusal threshold, -20 points). **Frames below 2000 m (46; the metadata of the
frames above 2000 m is considered unreliable): accuracy 0.854 -> 0.876 (+0.022, +10 points), carried by two frames (+4, +6); paired
bootstrap 95 % interval of the difference 0.000 .. +0.057**. 46 of 46 comparable answers move by a median of 1.55 m (p90 4.4, max 6.2 m),
median error against the truth unchanged (12.88 vs 12.51 m; 8 frames closer, 9 farther by more than 1 m). Cost: `prep` 2.67 -> 2.81 s
(+0.14 s), wall 11.56 -> 11.66 s per image.
Not checked: a larger dev set (the benefit is small and rests on 2 frames), the Orin NX, whether the 0.556 refusal threshold (tuned for
the old preprocessing) still suits the new order.

## 7.2.0 (2026-12-05): precomputed coarse map features (on by default), uncompressed map cache, per-frame time split

The uncompressed cache holds the same pixels (answers identical). The precomputed coarse features are **on by default**
(`SETTINGS["coarse_precomputed"] = True`; off with `HIGH_ALT_SETTINGS_JSON='{"coarse_precomputed": false}'`) and move the
coarse scores a little: Orin Nano, 50 dev frames >= 500 m with 5 km offsets, off vs on: answers shift by a median of 0.5 m
(p90 2.5 m, max 5.9 m), median error against the truth 12.79 vs 12.80 m, one frame crosses the 0.556 tile refusal threshold
(refused -> answered), wall time 12.45 -> 11.56 s per image (-0.89 s: map features 0.89 s -> 0, precomputed window reads
+0.88 s), serve start-up +112 s (SHA-256 check of the 6.6 GB features), peak memory 6.1 -> 4.9 GB.
`map_prep.FORMAT_VERSION` 1 -> 2: re-run `code/preprocess` (Nano: 847 s, coarse_feat 6.62 GB in 606 s).

- `map_prep/coarse_feat.py` (new): the coarse search's map features (CFOG, 9 channels) computed ONCE for the whole map on a
  ladder of pixel sizes (2.0 ... 22.6 m, 4 steps per octave), stored as uint8 `.npy` under
  `<preprocess>/high_alt/coarse_feat/` with `coarse_feat.json` (grid, stretch, SHA-256). Built by `prepare.run` after the map
  cache; a failure there is a WARNING (partial files removed) and serve computes the features on the fly. The serve-time
  fallback build into `/tmp` (RAM) never builds them. Disk: ~0.8 GB per 100 km2 of map (measured 74 MB for 9 km2).
- `runner/area.py`: `coarse_search` / `_coarse_search_bands` / `area_coarse` take `coarse_feat` (a `Bound` of the frame).
  When a ladder level is at most one step (+19 %) coarser than the coarse pixel, the coarse pixel becomes that level and the
  map window is cropped + warped from it (with the orientation channels turned by the grid-north angle) instead of read
  from the GeoTIFF and run through `cfog_torch`. Frames that use the pooled fingerprint (K > 1) keep the original path
  exactly. `info["coarse_src"]` / the `coarse_src` column say which path ran. `cfog_torch` gained `lohi` / `fill` (fixed
  stretch for the tile-by-tile build; default None = unchanged).
- `runner/locate.py`: `Locator(coarse_feat=...)` binds the features to each frame's search centre.
- `runner/serve.py`: setting `coarse_precomputed` (default True; off: `HIGH_ALT_SETTINGS_JSON='{"coarse_precomputed":
  false}'`), features loaded and SHA-256 verified in `load()` (memory-mapped: nothing is read into RAM up front); the frame
  log line now also prints `split s: map / feat / coarse / fine / sweep / tile` and the coarse source.
- `map_prep/cache.py`: the x2/x4/x8 copies are written uncompressed (`COPY_COMPRESS = None`; was deflate). Same pixels.
  Measured on x86 (cold GDAL cache): a 4400 px coarse window from the x2 copy 1.09 s -> 0.36 s; 2400 px from x4 0.31 -> 0.07 s.

Checks (x86, Python 3.10, numpy 1.26.4, OpenCV 4.10.0.84, torch 2.8.0 CPU, rasterio 1.4.4; `tests/high_alt`: 82 passed,
7 skipped (CUDA)):
- `test_coarse_feat.py`: precomputed window vs `cfog_torch(sample_window)` on a map whose grid is ~6 deg off true north:
  correlation 0.999 (without the orientation correction 0.975, with the wrong sign 0.900); `coarse_search` finds the drone
  with either path; `prepare.run` -> `load_manifest` -> `CoarseFeatures.load` -> `Locator` answers within 2 m of the
  on-the-fly Locator on the synthetic scene.
- One 5000 x 5000 px coarse window (13 km map, CPU torch): on the fly 17.9 s, peak RSS +5.7 GB; precomputed 3.0 s,
  +1.7 GB (0.86 GB of it is the returned float32 window, which the on-the-fly path returns too). On the Orin the feature
  part runs on the GPU in both paths; there GPU memory is system memory, so the lower peak matters as much as the time.

Checked on the Jetson (Orin Nano, 2026-12-05, 50 dev frames >= 500 m): see above; the logs are in docs/bench_results/nano_2026-12-05/.
Not yet checked: a larger dev set, the Orin NX, and the coarse rank of the truth.

## 7.1.0 (2026-12-04): MaDCoW without torch, same answers

`image_proc.Preprocessor` runs MaDCoW on the new `image_proc/tirpp/madcow_np.py` by default (`$HIGH_ALT_MADCOW=numpy`;
`torch` selects `tirpp/madcow.py`, the 7.0.0 code, which is unchanged). New modules: `tirpp/madcow_np.py` (warper),
`tirpp/lbfgs_np.py` (torch.optim.LBFGS strong-Wolfe port), `tirpp/torch_numerics.py` (torch 2.8.0 CPU kernel replicas).

Answers unchanged on the Jetson: with its default numerics on aarch64, madcow_np reproduces the Jetson torch wheel's float64
arithmetic (cascade sums with 2 lanes, the BLAS ddot_/daxpy_ torch links, autograd formulas and accumulation order,
CrossKernel's FMA contraction, torch's 0-d tensor semantics in L-BFGS), so mesh, map_x, map_y and mask are bit-identical
to madcow.py. Checked: `tests/jetson/madcow_bit_identical.py` in the Jetson base image under qemu cortex-a78ae with the
Dockerfile's torch wheel and system OpenBLAS (12/12 synthetic frames bit-identical); `tests/jetson/probe_torch_kernels.py`
records the kernel behaviour the defaults assume. On x86 (development only) the default is NumPy's own rounding: the
same algorithm within the torch warp's 1-ulp sensitivity, not bit-identical (`tests/high_alt/test_madcow_np.py`).

Speed (single thread): x86 413 -> 186 ms per frame for the warp; Jetson under emulation 5.5-9.9 s -> 2.5-3.3 s. To be
timed on the device.

## 7.0.0 (2026-12-04): code_v7_fast ported to the Jetson

Source: `code_v7_fast` (Python 3.11, numpy 2.4.6, opencv-python 5.0.0.93, torch 2.14.1, scipy 1.17.1, pyproj 3.7.2,
rasterio 1.4.4, pandas 3.1.1).
Target: Python 3.10, numpy 1.26.4, opencv-contrib-python-headless 4.10.0.84, torch 2.8.0 (Jetson), scipy 1.15.3,
pyproj 3.7.1, rasterio 1.4.4; no pandas.

Same algorithm and settings as `code_v7_fast/run_tile.sh` (FAST=all, tile rule 5/9, coarse temperature bands up to 25 C).

Layout: `ppt/` is split into components. Module moves:

| v7 | 7.0.0 |
|---|---|
| `ppt/device.py`, `scoring.py`, `fast.py` | `common/` |
| `ppt/maps/` (cache, geo, dem, dem_gate) | `map_prep/` |
| `ppt/preprocess/` (incl. `tirpp/`) | `image_proc/` |
| `ppt/photo/` | `image_proc/photo/` |
| `ppt/search/` | `runner/` |
| `ppt/matching/dense.py` | `runner/matching/dense.py` |
| `ppt/preprocess/weights/` | `models/high_alt/weights/` (mounted at `/data/models`) |

Not ported (development only): `tests/` (moved to `container_jetson/tests/high_alt/`), `tools/`, `scripts/evaluate.py`,
`coarse_recall.py`, `compare_timing.py`, `equiv_check.py`, the unused `matching/descriptors.py`.

Step 1, mechanical: files copied, every `ppt` import rewritten to an absolute `high_alt.*` import. A diff against v7
shows no changed line other than imports. Every module imports under Python 3.10 with the target versions.

### map_prep (7.0.0, FORMAT_VERSION 1)
- `cache.py`: `set_cache_root(path | None)` / `get_cache_root()`. The hashed copies and manifest of every map live in
  one folder (same v7 file names `<stem>.x2/.x4/.x8.tif`, `<stem>.cache.json`), because `/data/map` is read-only.
  None = v7 (`<map dir>/map_cache/`). Two maps with one stem raise `CacheError`.
- New `prepare.py` = v7 `scripts/prepare_map.py` (maps finer than 0.56 m averaged down, k = round(0.56 / pixel)) +
  `scripts/build_map_cache.py` + `run.py`'s map search. `run()` writes `/data/preprocess/high_alt/{maps/, map_cache/,
  manifest.json}`; `load_manifest()` / `ensure_prepared()` for serve. `ensure_prepared` falls back to building in
  `/tmp/high_alt_prep` when `/data/preprocess` is missing, stale or fails verification, and never writes to
  `/data/preprocess` or `/data/map`.
- `code/preprocess`: runs `prepare.run`, appends to `preprocess.log` with the component versions, keeps `map_files.json`.
- Answers unchanged. Checked: base copies and x2/x4/x8 copies byte-identical (SHA-256) to v7's scripts on the same
  synthetic maps (0.28 m 1-band with nodata, 0.30 m 3-band, 0.56 m); `cache.json` identical apart from `created`.
- Not byte-reproducible across runs: `created` and `timings` in `manifest.json` and `cache.json`. All `.tif` files are.
- **Lat/lon maps fixed.** v7 used `abs(transform.a)` as the pixel size in metres everywhere. For a geographic CRS
  (EPSG:4326, as in the kit's sample map) that is degrees: the base copy came out 0 x 0 px and preprocessing crashed, and
  every cache-level choice was wrong. New `geo.pixel_size_m(ds)`: identical to `abs(transform.a)` for projected maps
  in metres; for lat/lon maps the geodesic size of one pixel step at the raster centre, the larger of x and y (so a
  read is never coarser than the window's pixel). Used by `OrthoRaster.res`, `cache.build` and `prepare.base_factor` /
  `base_copy`. Checked: the 11 synthetic UTM outputs are still byte-identical to v7; a smooth 0.28 m EPSG:4326 map
  prepares (k = 2, levels 1.11 / 2.23 / 4.46 m) and windows read at gsd 0.33-5 m, incl. the > 4 Mpx path, correlate
  1.0000 with the known field; the kit's sample map prepares.
- `code/preprocess` folder overrides renamed to `GEOLOC_MAP_DIR`, `GEOLOC_PREPROCESS_DIR`, `GEOLOC_PREPROCESS_LOG`
  (the names `code/run` and `runner/serve.py` use).
- Kept on `cv2` on purpose: the bilinear `warpAffine` / `remap` map-window reads in `geo.py` still round to 1/32 px on
  OpenCV 4.10. An OpenCV-5-exact emulation moved answers by < 4 mm on synthetic frames and cost about 12 s per frame
  of CPU (mostly the 25 Mpx coarse window).

### image_proc (7.0.0)
- `Preprocessor(steps, weights_dir=None)`: weights from `weights_dir`, else `$HIGH_ALT_WEIGHTS`, else
  `/data/models/high_alt/weights`, else the repo copy `models/high_alt/weights`; `FileNotFoundError` lists the paths.
- **OpenCV 4.10 fix.** OpenCV 4.x rounds `cv2.remap` / `cv2.warpAffine` sample coordinates to 1/32 px for bilinear and
  bicubic interpolation; OpenCV 5.0 (v7's version) uses the exact value (remap at x = 7.016: 7.03125 on 4.10, 7.016 on
  5.0). `nadir_invert.invert_map` keeps a pixel only when its residual is < 0.01 px, so on 4.10 about 75 % of every frame
  became no-data. New `image_proc/cv_compat.py`: `remap` / `remap_multi` reproduce OpenCV 5.0's remap in numpy,
  bit-exact against opencv-python 5.0.0.93 (one exception never used here: bicubic + BORDER_CONSTANT with a huge border
  value, 1 ulp); on OpenCV 5 they call `cv2.remap`. Used by `nadir_invert`, `Preprocessor`, `tirpp.geometry.Undistorter`,
  `tirpp.madcow`, `photo.rectify`. Cost: CPU numpy, about 2-4x `cv2.remap`.
- `enhance.clahe(valid=...)` and `make_undistorter("carroll_*" | "recdiffusion_*")` raise `NotImplementedError`: v7
  imports `tirpp/denoise`, `carroll`, `recdiffusion` lazily but never shipped them, and nothing calls these paths.
- Answers: identical to v7 on v7's stack; identical to v7 (with the same remap fix) on the target stack. Original stack
  vs target stack on 4 synthetic frames: mean 0.007-8 LSB of 65 535, up to 17 of 81 920 valid-mask flips, MaDCoW maps
  within 0.1 px; `rectify` bit-identical. Cause: 1-ulp torch / numpy-1.26 promotion differences amplified by the MaDCoW
  solver; changing torch CPU threads 2 -> 6 moves the output by the same order.

### runner (7.0.0) and the serve wiring
- New `runner/serve.py`: the competition serve adapter, replacing v7's batch loop `scripts/run_frame.py`.
  - `load()`: logs `high_alt.versions()`; `map_prep.prepare.ensure_prepared(verify=True, check_hashes=True)` and
    `cache.set_cache_root`; builds `Locator` and `Preprocessor` with `run_tile.sh`'s settings (one `SETTINGS` dict:
    FAST=all with prefetch off, since prefetch is a run_frame-only thread; area radius 5000 m, topk 4, Sobel 3, fine
    stage rank1, map cache, tile rule 5/9, height temps 10-50 C, coarse temp max 25 C, preprocess
    restormer,madcow,demgate, frame time limit 25 s). DEM from `<models>/dem` (none: warning, demgate off, as v7
    `run.py`). cuFFT plan cache capped at 64 plans (window sizes change every frame; answers unchanged). Warm-up of one
    synthetic frame when CUDA is visible (`HIGH_ALT_WARMUP` auto|0|1), with every per-frame cache reset after it.
  - `localize_one()`: v7's per-frame body. Metadata strings are converted to floats exactly as v7's pandas 3.1.1 did
    (bit-checked on 417 rows). `ok` -> `(lat, lon, tile_cons)`; refused / no_match / error / time limit -> None, with
    the reason and the would-be answer on stderr. The pipeline's own prints go to stderr, never stdout.
  - Confidence = `tile_cons`, v7's tile-consensus refusal statistic, in [0, 1] (>= 5/9 when answered).
- `runner/*` and `common/*`: unchanged from v7 apart from imports. `matching/dense.py:265` (`warpAffine` in the turn
  warp) is left on cv2: on CUDA, FAST=all's `gpu_warp` replaces it with `grid_sample`, and an OpenCV-5-exact version
  changed nothing on the CPU path.
- New `code/pipeline_high.py` (adapter the altitude router imports). If `serve.load()` raises, it logs the traceback
  and its frames answer no_match instead of failing the start-up.
- `code/run` 1.1.0: uses `altitude_router.AltitudeRouter`; folder overrides `GEOLOC_*`; skips blank stdin lines and
  rows without a filename (the kit template raised `KeyError`).
- Answers on a synthetic scene (6 km UTM map, flat DEM, 3 frames at 600 / 900 / 1200 m, start 1.5-3.2 km off, no time
  limit): identical to v7 to 8 decimals on the target stack with the same remap numerics; 0.9-4.6 mm from v7 on its
  original stack (Py 3.11, numpy 2.4.6, OpenCV 5.0.0.93, torch 2.14.1), same statuses, all within 2 m of the truth.
  Kit noise sample: 8/8 `no_match`, no crash.

### Not yet measured (to do on the Jetson)
- Per-frame time on the Orin NX at 15 W. The 25 s Locator cap starts after reading and preprocessing the frame, and a
  running stage cannot be interrupted. On an x86 CPU without a GPU, preprocessing alone took 31-39 s (Restormer) and
  MaDCoW 6-12 s; Restormer runs on the GPU on the Jetson, MaDCoW stays on the CPU.
- GPU numerics (TF32 convolutions in Restormer, cuFFT), the warm-up, GPU memory peaks (coarse search about 2-3 GB).
- Map preparation time on the Jetson if `/data/preprocess` is missing (fallback build into `/tmp`, 10 min start-up cap).

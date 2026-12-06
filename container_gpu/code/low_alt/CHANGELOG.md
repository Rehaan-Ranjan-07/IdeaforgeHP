# low_alt changelog

One entry per version: what changed, whether answers changed, and how that was checked.
Versioning rules: `low_alt/__init__.py`.

## 4.0.0 (2026-12-06): image preprocessing Restormer -> MaDCoW -> DEM at every altitude, no CLAHE

MAJOR: answers change on purpose for every frame. Two user decisions (6 Dec):
1. Fixed order: sensor fix -> Restormer -> MaDCoW + Wallis -> DEM for every low_alt frame. Up to 3.4.0 the finalised preprocessing switched
   to MaDCoW + Wallis -> Restormer from 500 m (its own switch, separate from the router's 750 m split).
   `third_party/final_prep/main.py`: `Preprocessor(..., order="restormer_first")` replaces `alt_threshold=500.0`; CLI `--order` replaces
   `--alt-threshold`; `order="madcow_first"` keeps the old high branch selectable. The output's `branch` ("low" / "high", D's `prep_branch`)
   now names the order, so every low_alt frame logs "low".
2. CLAHE removed. `final_prep/main.py` has no `clahe_after` / `clahe_clip` / `clahe_blend`, no `ortho_clahe` output, no `--no-clahe` /
   `--clahe-*` flags. `prep_v2.GEOLOC_PREP_FINAL_FRAME` accepts only `plain`, now the default (2.2.0-3.4.0: `clahe`, the CLAHE frame for
   both tiles; "clahe" is now refused at import). So D's retrieval tile = `ortho` (Restormer + MaDCoW, no Wallis) and its match tile
   (CFOG / X3 / B) = `ortho_wallis`, as the 5 Dec F'' (user choice).
- `prep_v2.py`: the order is part of the `GEOLOC_PREP_CACHE` file name (with the frame name), so nothing cached by 3.x is reused.
See `final_prep/PATCHES.md`. Legacy mode's `GEOLOC_THERMAL_CLAHE` (off by default, refused with `GEOLOC_PREP=v2`) is untouched.
Answers: change for every frame (no CLAHE, other retrieval tile); frames from 500 m to 750 m also change order. Not measured on the dev set
or the Jetson.
Tests (`tests/low_alt/test_f2.py`): `test_final_prep_order_is_restormer_first_at_every_altitude` (step order at 100 / 499 / 500 / 740 m with
stubbed steps; madcow_first gives the old order; an unknown order is refused), `test_final_prep_has_no_clahe`, `test_prep_v2_final_frame_*`
(plain only; retrieval = ortho, match = Wallis ortho).

## 3.4.0 (2026-12-06): B never loads for high-altitude frames; the first low frame waits for it

User requirement: B's worker must not load when the frames are high-altitude ones (B serves low_alt only). 3.3.0's eager start loaded it in `load()`,
before any frame's altitude is known, so a run of frames >= 750 m held it (~1.5-2 GB) for nothing. Now:
- `f2.json` `b.start` = **lazy** again: the worker is started in the background by the first low-altitude frame (`Localizer._b_client`, 2.1.1), now
  as the first thing `localize_one` does (before it was after preprocessing and embedding), so the worker's start-up overlaps that frame's whole D
  pipeline. Frames routed to high_alt never reach low_alt (`altitude_router`), so they never start it. Once started it stays up for the rest of the run.
- New `b.wait_on_start` = **true**: a frame that arrives while the worker is starting keeps its B request and, at its decision (`_b_collect`, after D's
  whole frame, which overlaps the worker's start), waits for the worker at most until only `min_budget_s` + 4 s + `safety_s` of the 30 s are left,
  then submits with the time that is left (at most `budget_s` 8.5 s). Before (2.1.1-3.2.0) such frames were answered by D alone. If the worker is not
  ready in time the frame is D's alone (`b_skipped` = "B still starting"), as before.
- `GEOLOC_B_START=eager` restores 3.3.0 (worker started in `load()`, before READY).
Answers: frames >= 750 m unchanged (B was never used for them). Low frames: the first low frame(s) can now get B's reply where 3.2.0 answered with D
alone; compared with 3.3.0, the first low frame spends up to the worker's start-up time (7 s on the Orin Nano) waiting, inside its budget.
Memory: the worker now starts while D holds its per-frame GPU memory. On the Orin Nano 8 GB that start fails (CUDA out of memory, see 3.3.0); on the
Orin NX 16 GB (~13 GB available) it is expected to fit, not yet run there.
Tests (`tests/low_alt/test_f2.py`): default lazy + wait; localize_one starts the worker before any other work; a starting worker is waited for and the request submitted with the time left; no wait when the
frame's time is too short; high-altitude frames routed by `AltitudeRouter` never start the worker, the first low frame does; eager still selectable.

## 3.3.0 (2026-12-06): B's worker starts eagerly, before READY

`f2.json` `b.start` lazy -> **eager** (user decision): `Localizer.load()` starts B's worker (`_b_boot`), so it is ready before READY instead of being
started in the background by the first low-altitude frame. `GEOLOC_B_START=lazy` restores 2.1.1's lazy start.
Why: with the lazy start, frames that arrive while B is still loading are answered by D alone, and a worker that starts during a frame competes with
D's per-frame GPU memory. Eager start does the loading in the untimed start-up.
Answers: change only where the lazy start left B out (the frames before B was ready, or every frame when B failed to start); with B up from the start
every low frame gets B's reply. Start-up: +10 s (Orin Nano: READY after 63 s instead of 53 s; limit 10 min).
**Memory: needs the Orin NX 16 GB.** Measured on the Orin Nano 8 GB (main 351a7c2, 50 Pokaran frames < 750 m, whole-map assets):
- lazy (3.2.0): B's worker failed to start with CUDA out of memory (D already resident), so all 50 frames were D alone: accuracy 0.854, 1 frame lost
  to a cuFFT error.
- eager: B's worker started (7 s, per-frame circle reads), but then B replied `status=error` (CUDA out of memory) on every frame it logged (7 of 7),
  and D failed with a CUDA / NVML out-of-memory error on 5 of 22 and 3 of 10 frames (two runs, both stopped early); system memory peaked at 7.1 of
  7.6 GB with 1.9 GB in swap (serve ~4-5 GB RSS + B's worker ~1.5-2 GB, plus GPU memory).
On the NX (~13 GB available) that demand (~9 GB) fits. **Not yet run on an NX**: check there that no frame logs a CUDA / NVML error and that B replies
`ok`. B's worker is now resident even when every frame goes to high_alt (~1.5-2 GB), memory high_alt shares.

## 3.2.0 (2026-12-06): tiles only up to 1810 m (D and B), since low_alt only answers frames below 750 m

The router sends frames at >= 750 m to high_alt, so low_alt never needs the 2560 m and 3620 m tiles. Both tilings now stop at 1810 m:
D's banks (`preprocess.py` SAMF_EVAL_N_LEVELS 10 -> 8: 160, 226, 320, 453, 640, 905, 1280, 1810 m) and B's indexes (`b_index.MAX_SIZE_M` 3620 -> 1810).
Why 1810 and not 1280: the level is the tile size nearest (log scale) to the frame's footprint, 320 px x h / fx (~1.58 h with fx ~202), where h is the
height above ground from the DEM gate. At 750 m that is ~1190 m -> 1280 m tiles; 1810 m is only picked above h ~960 m. h can exceed the reported
altitude (ground below the take-off point) and fx comes from each frame's metadata, so 1810 m is kept as one level of margin (covers h up to ~1360 m).
Answers: unchanged for every frame below that height: levels are chosen independently and whitened per level, so dropping the top levels changes
nothing for the others. A frame above ~1360 m height above ground (not expected below 750 m altitude) would get 1810 m tiles instead of larger ones.
Saves ~0.3 % of tiles (the small levels dominate). Maps preprocessed before 3.2.0 keep working (serve uses the levels that exist). If
GEOLOC_ALT_SPLIT_M is raised above 750 m, raise MAX_SIZE_M / N_LEVELS with it.

## 3.1.0 (2026-12-06): per-frame time limit 30 s (was 25.5 s)

`locate.localize_one`: the default limit is now `config.PER_IMAGE_SECONDS` = 30 s instead of 0.85 x 30 = 25.5 s (user decision). The limit decides when D
stops before / inside X3 (no D answer) and how long a B reply is waited for. Answers change only for frames that took 25.5-30 s; frames under 25.5 s
are unchanged. No margin is left inside the 30 s for the time before and after localize_one (frame read, RESULT line), so a frame that uses the whole
limit can finish just past 30 s. `max_seconds` in constants.json or the `max_seconds` argument still override it.

## 3.0.1 (2026-12-06): B's Config A loads DINOv2 from the local hub folder, no network

B's `pipeline/embedders.py` `_build_lora_dinov2` called `torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", trust_repo=True)`. In that form
torch.hub (`_parse_repo_info`) opens `https://github.com/facebookresearch/dinov2/tree/main/` on every call (B's worker start, B's index build) and only
falls back to the cache when there is no connection; it also writes `TORCH_HOME/hub/trusted_list`. Now it loads `<TORCH_HOME>/hub/facebookresearch_dinov2_main`
with `source="local"`, exactly as D's `configa_dinov2_embed.py` already did (FileNotFoundError if the folder is missing). Same repo files and weights
(`hub/checkpoints`), so the same model: answers unchanged. 2.4.1's scratch TORCH_HOME with a `trusted_list` (`b_index.writable_torch_home`, used by the build
and `b_client`) is removed: local loading reads nothing it needs and writes nothing, so the read-only `/data/models` works as is.
Test: `tests/low_alt/test_assets.py::test_b_config_a_loads_dinov2_from_the_local_hub_folder_without_network` (network calls raise, hub folder read-only);
it fails on the old code with `network access: https://github.com/facebookresearch/dinov2/tree/main/`.

## 3.0.0 (2026-12-06): final preprocessing order: Wallis inside the MaDCoW step, CLAHE last, at all altitudes

MAJOR: answers change on purpose for every frame. Final order (user decision, 6 Dec), in `third_party/final_prep/main.py`:
- alt < 500 m: sensor fix -> Restormer -> MaDCoW + Wallis -> CLAHE
- alt >= 500 m: sensor fix -> MaDCoW + Wallis -> Restormer -> CLAHE
Before (2.2.0-2.5.0, the delivered `final_preprocess_pipeline`): CLAHE and Wallis were both applied to the same Restormer + MaDCoW frame side by side
(`ortho_wallis`, `ortho_clahe`), and D used `ortho_clahe` = CLAHE without Wallis. Now `ortho_clahe` = CLAHE of the Wallis'd frame, still D's frame for
retrieval and matching (and B's match frame). `ortho_wallis` = the frame before CLAHE; in the high branch `ortho` already contains Wallis.
Checked: order of the calls in both branches on a synthetic frame (restore, wallis, clahe / wallis, restore, clahe), same valid area, map source unchanged.
**Not re-scored**: the F'' scores (Drive `final_low_jet`, the vast runs) are for the delivered order; this order differs from Drive's frozen code.tar.
Same order in high_alt 10.0.0.

## 2.5.0 (2026-12-06): per-frame 5 km circle loading; DIS fallback for a missing MaDCoW map

**Per-frame circle.** Before, serve loaded both of D's tile banks into RAM at start-up and whitened them there, and B's worker held both of its
whitened indexes on the GPU. Now `code/preprocess` writes the same whitened rows once as flat `.npy` files (D: `<pre>/low_alt/circle/`, `circle.py`
`export_d`, the start-up loop moved to `whiten.whiten_rows`; B: `<pre>/low_alt/B/idx_*/circle/`, `third_party/b_backend/circle_index.py`, run by
`b_index.export_circle` in B's interpreter). Serve keeps only tile centres and each level's (mu, W) in memory; each search memory-maps its level,
reads only the rows inside radius_m + tile/2 of the search centre (D into RAM, B onto the GPU), scores them and drops them.
Without the export (or with a stale one, or `GEOLOC_LOW_CIRCLE=0`) serve loads everything as before.
Answers unchanged. Checked on vast (2x RTX 4090) on the 7-scene Pokaran bank: every exported row bit-identical to the start-up rows (D: 20 levels,
both banks; B: 10 sizes, both models, incl. (mu, W)), and scores bit-identical on 20 random 5 km circles per level (D `_scored`, B `score_all`).
Per-search cost with the files in page cache: D 1-110 ms per level and bank (160 m level slowest), B 1-30 ms; the first read of a frame's circle
from disk adds the I/O. Disk: +1.2 GB (D) and the whitened B rows for that map. The rows are now whitened on the preprocessing server instead of
on the Jetson; the arithmetic is the same, the last bits can differ between machines.

**DIS fallback** (`third_party/final_prep/map_recover.py`, `final_prep/PATCHES.md`): when MaDCoW's warp map is missing or unusable, the map is
recovered with `newprep/nadir.py`'s `init_map` + `refine_map` (DIS optical flow); a recovery with NCC < 0.5 raises (no_match). With MaDCoW's map
present the output is bit-identical (Dahisar frames). The same module is used by high_alt (image_proc 8.1.0).

## 2.4.1 (2026-12-06): B's Config A loads from a read-only models folder

Found by running the 2.4.0 build on the Pokhran map in the `team5624-gpu` image (`--read-only`, models mounted `:ro`): B's `index` step failed in
Config A's `torch.hub.load("facebookresearch/dinov2", trust_repo=True)`, which writes `<TORCH_HOME>/hub/trusted_list` (`OSError: [Errno 30] Read-only
file system`). B's worker at serve calls the same function, so Config A would have failed there too (B off, D alone).
- `b_index.writable_torch_home(torch_home)`: a scratch `TORCH_HOME` (`<TMPDIR>/low_alt_torch_home`) whose `hub/` links to the models' `hub/` entries
  (DINOv2 checkout, checkpoints) plus a `trusted_list` with `facebookresearch`. Used for the build's interpreter (`_env`) and for B's worker
  (`b_client.BClient`, from the inherited `TORCH_HOME`). B's vendored code is unchanged; no file is added to `models/`.
- Checked: `hub.load` in the image with models read-only and no `trusted_list` -> loads; then the full build (D1 + Config A indexes, whitening) ran
  to the end on the Pokhran map (2 maps, 10 sizes each, 6.4 GB, 38 min) and `assets.check` / `b_index.check` report nothing missing.
  **Not run:** B's worker on these indexes (serve with B on).
Answers unchanged.

## 2.4.0 (2026-12-06): B's tile indexes built by code/preprocess, checked at serve

Before, B's indexes (`<preprocess>/low_alt/B/idx_d1`, `idx_cfga`) came only from the source package's prebuilt `assets/<site>/B/`; `code/preprocess`
never built them, so on a new region B was always off and D answered alone. Now `low_alt/b_index.py` runs the source package's B map
preprocessing (6 Dec `final_low_jet` code.tar, sha256 c55aa729..., `code/run_f2.sh`) with B's own code, vendored unchanged:
- overviews of every map (levels 2..64, average, DEFLATE, as run_f2.sh), written as external overviews of a VRT per map in `B/maps/` because
  `/data/map` is read-only (run_f2.sh writes them into the map file); on any failure a WARNING and the map files are indexed without overviews;
- `scripts/final_pipeline.py index --config cfg_B.json --map <maps> --whole --max-size 3620`: both retrieval models (SAMF-D1 252 px, Config A
  224 px), tiles 160 m ... 3620 m at a 0.4 step, > 50 % no-data dropped (`pipeline/build_index.py`);
- `scripts/final_pipeline.py whiten --config cfg_B.json`: `whiten_d1024.npz` in each index (`pipeline.locate.Index._whiten`, learned on the GPU server;
  serve then only reads it, `/data/preprocess` being read-only there). Layout = the package's `assets/<site>/B/idx_*` (raw shards + whitening cache).
- `B/cfg_B.json` (the config built with), `B/b_manifest.json` (map files, sizes, overviews used, seconds, bytes); `map_manifest.json` gets `b`.
Differences from run_f2.sh, forced by the container: `--whole` instead of `--meta <frames>` (preprocessing never sees the frames: the index covers
every map position with data, not 5 km around the frames' start points), `--max-size` always 3620 (run_f2.sh: 3620 when the site has frames above
600 m, else 640; low_alt answers up to the router's 750 m split), the overview VRTs. B's config is one function (`b_index.pipe_config`), used both
for the build and by `locate._start_b`, with the same values as 2.1.0.
Vendored for the build (byte-identical, `third_party/VENDORED.md`): `SAMF-work/`, `models/dinov2-base/config.json`, `scripts/final_pipeline.py`.
The build runs in its own interpreter as B's worker does (only `b_backend/stubs` on PYTHONPATH: no faiss / pandas in the image; `TORCH_HOME` =
`models/low_alt/torch` for Config A's DINOv2, as D's tile banks; offline). Only built with B's back-end on (`f2.json` b.on; `GEOLOC_LOW_B=0` / legacy skip it);
a failure stops low_alt's preprocessing (`map_manifest.json` is not written).

Serve (`assets.py`): with B on, B's indexes are now **essential** (`b_index.check`): `b_manifest.json` listing exactly the current map files, and per
index `manifest.json`, the shards of every size it lists and `whiten_d1024.npz` with every size's mean and projection. Missing -> RuntimeError
before any model loads (pipeline_low answers no_match for every low-altitude frame), as for D's artefacts; `GEOLOC_LOW_B=0` runs D alone without them.
Before 2.4.0 they were optional (B off, D alone). Answers with B's indexes present are 2.1.x's.
**Not run or measured** (ported without tests by request): the build itself (time and size on a ~100 x 100 km region are unknown: the
package's Pokaran index, 5 km around 500 frames, was ~489k D1 tiles / ~8 GB raw; a whole region holds several times that), the overview VRTs,
B's memory on the Orin with whole-region indexes (the worker loads the raw 8192-d D1 index and whitens it at start: `pipeline.export_whitened`
would ship a ~1/8-size whitened index instead), `tests/low_alt/test_assets.py` (updated for the new rule, not run).

## 2.3.0 (2026-12-06): serve checks the map artefacts, never builds them

End-term guidelines 1.1 / 1.3: ideaForge runs `code/preprocess` on the GPU server and the containers only load its output.
`assets.py` (`require`, called first in `Localizer.load`, before any model is loaded): essential = `map_manifest.json` listing exactly the
current map files, every pyramid copy (`<scene>_x{2..64}.tif` + `.done`), both tile banks (`samf/tiles`, `cfga/tiles`, same number of
levels), the `whiten/` folder. Anything missing -> RuntimeError naming every item, and `pipeline_low` answers no_match for every
low-altitude frame. Optional (a log line): `ladder/`, B's `idx_d1` / `idx_cfga` (only looked for with B on). Before, a missing pyramid
or whitening was silently tolerated (full-resolution reads, unwhitened embeddings). `code/run` (1.4.0) stops before READY (exit 1)
when neither pipeline loads. `code/preprocess` is unchanged: it always builds. Answers with complete artefacts never change.
Checks: `tests/low_alt/test_assets.py` (10: complete set passes; each essential item missing stops; another map stops; optional items only
log; Localizer.load stops before torch is imported; run serve exits without READY when no pipeline loads).

## 2.2.1 (2026-12-06): confidence off by default

`f2.json` `confidence.on` = **false** (`GEOLOC_LOW_CONF=1` turns it on). Off: `Fix.confidence` is 2.1.1's again (D: X3's inlier ratio; B
alone: 0.5; B+D: X3's inlier ratio as before) and the confidence-only X3 matches never run, whatever `x3_conf` / `GEOLOC_X3_CONF` say (they
serve the confidence alone), so 2.2.0's extra matcher time (up to ~4.5 s per frame on the Orin) is gone. Answers never change: neither the
confidence nor those matches decide anything. On: 2.2.0 exactly. The CLAHE frame stays on.
Checks: `tests/low_alt` (settings test extended: default off, `GEOLOC_LOW_CONF`, `x3_conf` forced off without it, legacy).

## 2.2.0 (2026-12-06): CLAHE frame and the a-contrario confidence (6 Dec `final_low_jet` package)

Answers change: D's frame is now the CLAHE image. Source: the 6 Dec `code.tar` (sha256 c55aa729...; its README: "CLAHE after Restormer +
MaDCoW, the final image after CLAHE is D's frame for both retrieval and matching, and therefore also B's"). Everything else in that
package's D / B / E0 is as in 2.1.1 (the X4 converged-solver check it adds was already in 2.0.0); the satellite assets are unchanged
(CLAHE applies to drone frames only), so no preprocessing rerun is needed.
- `third_party/final_prep/`: `main.py` and `tirpp/enhance.py` re-taken from the package. CLAHE (clip 2.0, 8 x 8 tiles, blend 1.0) on the
  denoised + MaDCoW frame in both altitude branches, remapped in the same single DEM / ortho step, extra output `ortho_clahe`;
  `clahe` fills outside the mask with the nearest valid value (`scipy.ndimage`, already in the image) instead of `denoise.fill_invalid`.
- `prep_v2.GEOLOC_PREP_FINAL_FRAME=clahe|plain` (default **clahe**): clahe = the CLAHE ortho is both the retrieval tile and the match tile
  (CFOG, X3, and B, which gets D's match frame); plain = 2.1.1 (plain ortho for retrieval, Wallis ortho for matching). The frame cache key
  and `geo["prep_frame"]` carry the setting.
- Confidence (`Fix.confidence`, the RESULT line's last field): `confidence.py` (= `final/confidence.py`, verbatim) via `f2.answer_confidence`,
  as `f2_combine.py`: posterior of the answer's place over D's verified X3 places (log10 NFA against the frame's own wrong-place null,
  `f2.x3_conf_places` = `x3_rerank.py`'s `x3_conf_places`) and B's checked place (`log10_nfa_b(sig_blocks, thr)`), places within 2 sigma
  merged. No fitted number. Replaces X3's inlier ratio (D) and the fixed 0.5 (B alone). Refusals are unchanged (no_match, no confidence).
- `f2.json` `x3_conf` (`GEOLOC_X3_CONF=0|1`, default on, as `ours_run.sh`): after X3's early stop the remaining candidates (up to 10) are
  matched for the confidence only (never a winner, never change the answer). **Port difference:** they stop once less than `reserve_s`
  (3 s) of the frame budget is left, so X4, B's reply and E0 still fit; the source ran them unconditionally in batch. With fewer than 3
  null samples the confidence falls back to the uniform null (`log10_nfa_d`), as the source does. Off: the confidence uses only the
  candidates matched before the early stop.

Checks (x86, py3.10, OpenCV 4.10, CPU; `tests/low_alt`: 41 passed, 9 new): the two synthetic frames (180 m low branch, 650 m high branch)
through `prep_v2._compute_final` vs the package's own `Preprocessor` (torch MaDCoW) on the same window: same valid masks, CLAHE tiles
corr >= 0.999999, max |diff| 0.0165 / 0.0020 on a 0-1 range (plain and Wallis tiles differ by the same order: it is the numpy MaDCoW port,
not CLAHE); CLAHE doubles the mean gradient vs the plain tile. `x3_conf_places` equals the source's lines on 300 random candidate logs;
`answer_confidence` equals `f2_combine.py`'s rule; `confidence.py` body sha256 0be2a323... **Not checked:** a full frame through `Localizer`
(no SAMF-D1 / Config A / MINIMA weights here), the Jetson, any score (the package README: "the final Dahisar / Pokaran scores of the CLAHE
version will be added after its runs"), and the latency of the confidence-only matches on the Orin: X3 was ~5.1 s/frame for 10 candidates
there (about 0.5 s a match), so after an early stop at rank r they add about (10 - r - 1) x 0.5 s, up to ~4.5 s, sharing the GPU with B.
`GEOLOC_X3_CONF=0` removes that cost (the confidence is then built from fewer null samples).

## router 1.2.0 (2026-12-05): GPU cache released after every frame

`altitude_router.release_gpu_cache()` runs `torch.cuda.empty_cache()` after each frame (also in B's worker after each request); `GEOLOC_EMPTY_CACHE=0`
turns it off. Why: memory log on the Orin during a low-altitude run with B resident: 14.3 GB in use of 15.6 GB, 1.2-1.3 GB available (serve process
3.1 GB resident, B worker 1.5 GB resident, the rest GPU memory shared with the CPU), after two OOM kills. Answers never change. Cost not measured
(re-allocation on the next frame); the effect on memory is not measured either: read `mem_map.csv` of the next run against the one before.

## router 1.1.0 (2026-12-05): altitude split 500 m -> 750 m

`altitude_router.ALT_SPLIT_M` default 750 (env `GEOLOC_ALT_SPLIT_M` still overrides): the low-altitude pipeline (F'', with B) now answers frames below 750 m, the
high-altitude one from 750 m. On the 500-frame Pokaran set that moves the frames of 500-750 m (80) from high_alt to low_alt. Not measured yet: F'' on
those frames in this port (the source package's own F'' runs scored all 500 frames through D + B, and B's index has the 1280 m level a 750 m frame needs).
The 500 m switch inside the finalised preprocessing (Restormer / MaDCoW order) is unrelated and unchanged.

## 2.1.1 (2026-12-05): B's worker starts on the first low-altitude frame (lazy), not at load

Why: on the Jetson (Orin 16 GB, shared CPU/GPU memory) two serve runs were OOM-killed (docker events: `oom`, exit 137, 23:25 and 23:49) right after
high-altitude frames while B's worker was resident (its CUDA context and two whitened tile indexes, about 2 GB of indexes plus the context) next to the
high-altitude pipeline's on-the-fly coarse features (GPU peaks 3.5-4 GB). B is only used by low-altitude frames.
- `b.start` in `f2.json` (`GEOLOC_B_START=lazy|eager`, default **lazy**): the first low-altitude frame starts the worker in a background thread (about
  40 s) and is answered by D alone, as are the frames until B is ready; a run of high-altitude frames never starts it. `eager` starts it in `load()` as in 2.1.0
  (use it for a low-altitude-only run so B is there from frame 1). `GEOLOC_LOW_B=0` still turns B off. Answers with B ready are unchanged.
- **Not fixed:** in a mixed run (the real harness) B stays resident after the first low frame, so the OOM risk for the high-altitude frames after it is
  unchanged. The fixes are precomputed coarse features for high_alt (smaller peak, much faster) and/or a smaller B; neither is done here.

## 2.1.0 (2026-12-05): B's back-end and E0 (F'' complete)

Answers change: frames D does not answer can now be answered by B, and frames where D and B disagree by more than 2 sigma are refused (F'' E0,
`f2.e0` = `f2_combine.py`). `GEOLOC_LOW_B=0` or `GEOLOC_LOW_MODE=legacy` turns B off (D alone, 2.0.0 behaviour).
- `third_party/b_backend/`: B's code unchanged (pipeline/, pipelineB/ppt, prep/, A's geoloc, tirpp from `kit/theirs_current`, stubs) and `worker.py` =
  `p4_shortlist.py` + `p4_b_backend(_opt).py` for one frame in memory: B's two whitened tile indexes, shared top-50 shortlist from D's query
  embeddings (SAMF-D1 + Config A, both polarities), cheap CFOG order, merge 0.25, whole-frame checks (heading +-12 deg, scale +-12 %), 5 x 5 block
  evidence test, answer iff sig >= log10(places / (1/3)), budget 8.5 s from the start of the back-end. Separate interpreter because B's package
  names (`pipeline`, `ppt`, `prep`, `geoloc`) collide with low_alt's vendored ones (the source package ran D and B in separate environments).
- `third_party/b_backend/stubs/pandas.py`: the image has no pandas (requirements.txt), B's `build_index.py` / `relief.py` import it at the top for CLI-only paths; the stub makes the import work and any call raise. (First Jetson start of B failed on exactly this.)
- `b_client.py`: starts the worker before READY, `submit` / `collect(timeout)`. Any failure disables B for the run (D alone).
- `locate.py`: D's frame (match frame, mask, gsd, offsets) and query embeddings are sent to B right after D's prep + embedding, so B runs while D
  votes, reranks and matches (`GEOLOC_B_OVERLAP=0`: after D, with the remaining time: budget = min(8.5, left - 4 - 2) s, skipped under 2 s).
  The reply is collected at the end (waits at most to the per-frame limit). Frames D abandons early (no candidates, time) can still get B's answer.
- Needs `<preprocess>/low_alt/B/idx_d1` and `idx_cfga` (B's tile indexes; source package `assets/<site>/B/`). **Not ported: building them from a map in
  `code/preprocess`** (B's `final_pipeline.py index` + its embedders); without the folder B is off and a log line says so.

Checks (x86, py3.10; `tests/low_alt`): E0 = the rules of `f2_combine.py` (9 cases); client protocol with a fake worker (reply, timeout, stale
reply dropped, start failure); every module the worker imports is vendored (clean interpreter). **Not checked:** the worker on a real index and map
(no assets here), any timing, GPU memory with two processes, any score. Two interpreters double the CUDA context and hold B's indexes (about
1.6 GB each in fp16 per the B code) in GPU memory next to D's models: unmeasured on the 16 GB Orin.

## 2.0.0 (2026-12-05): F'' on D's side (final_low_jet), MaDCoW stays torch-free

MAJOR: answers change on purpose. Source: the `final_low_jet` package (code.tar; `FINAL_AUDIT.md`, `constants_sweep/`). `GEOLOC_LOW_MODE=legacy`
restores 1.2.0 exactly (frozen R2na_x3 rule, 1-tile NMS, all 10 X3 candidates, constants.json preprocessing chain, paper SAMF);
`constants.json` and `rule/` are untouched (SHA-256 test). F'' parts, each a number from the source code, in `f2.json`:

- Finalised preprocessing (`third_party/final_prep/`, `prep_v2.GEOLOC_PREP_FINAL`): sensor fix -> Restormer -> MaDCoW below 500 m, sensor fix ->
  MaDCoW -> Restormer above, one DEM block (0.05 px inverse-map tolerance), Wallis for the match frame. **Its MaDCoW is `madcow_np`**
  (`final_prep/tirpp/madcow.py` is a shim; the delivered torch file is not vendored), so the 1.1.0 torch-free, Jetson-bit-exact MaDCoW is kept.
  `camera_maps.npz` is taken from `third_party/newprep/thermal` (identical sha256) when models/ holds only the checkpoint.
- SAMF-D1 replaces the paper's SAMF (`third_party/samf_d1/`, `GEOLOC_SAMF_IMPL=d1`; checkpoint `<models>/samf_d1/D1bestmodel.pth`). The tile
  banks and whitening must be built with it: `preprocess` passes the setting and records `retrieval.samf` in `map_manifest.json`; `Localizer.load`
  refuses a mismatch (a 1.x manifest = paper SAMF).
- NMS reach below 250 m (`f2.nms_reach`): a tile is suppressed only inside a kept tile's CFOG reach (0.25 x tile side, Chebyshev).
- X3 stops at the first valid fit with >= 30 inliers (pending candidate windows cancelled).
- Answer rule: D answers iff X3 has a valid geometric fit (replaces the 14-signal logistic rule and the texture file); position = X4 when accepted.
  `Fix.confidence` is now X3's inlier ratio (not a probability).
- X4 (`f2.x4_bic`): free-attitude pose from X3's inlier pairs, kept iff it lowers BIC (n2 ln(rms_fixed^2/rms_free^2) > 3 ln n2) and the solver converged;
  an X4 error keeps X3's position.
Not ported (stage 3): B's back-end and the E0 combination (three environments, 8.5 s budget; needs a Jetson timing). D answers alone here.

Checks (x86, Python 3.10, numpy 1.26.4, OpenCV 4.10; `tests/low_alt`: 24 passed): X4 identical to the source's `x4_pose.py` + `x4_bic.py` on 24 synthetic
frames (decisions equal, positions to 1e-9); reach NMS equals a reference loop; 1.x constants byte-identical; `prep_v2` FINAL misconfiguration raises.
The finalised preprocessing run on 2 synthetic raw frames (250 m branch) through `final_prep` + `madcow_np` vs the source's torch-MaDCoW folder: same
valid masks and offsets, tiles differ by <= 0.0054 on a 0-1 range (corr >= 0.999995; x86 is not the bit-exact platform), MaDCoW 0.18 s vs 0.5-0.76 s.
**Not checked:** a full frame through `Localizer` (no SAMF-D1 / Config A / MINIMA weights here), the Jetson, any score. The source README says F'' with this
preprocessing has not been scored end to end. Known issues carried over unchanged: the DEM is read at the search centre (`final_prep/dem_block.py:179`
via `anchor`), only active where a DEM tile exists (Pokaran); X3 thresholds (15 / 4 px / 1.3 / 15 deg) are now the whole rule.

## 1.2.0 (2026-12-05): precomputed map ladder for the CFOG rerank (opt-in), uncompressed pyramid, first-frame loads at start-up

Answers with the shipped settings: **unchanged** (`speed.json` `ladder.use = "off"`; the uncompressed pyramid holds the
same pixels; `compose_box` + `stretch_box` = the old `read_box`). `constants.json` and `rule/` are untouched (byte-identical).
Why: on the Jetson (4 Dec 2026, average per frame) CFOG took 3.2 s of 16.5 s, worst frame 22.5 s.

- `ladder.py` (new) + `speed.json` (new): map preprocessing resamples the map once onto a ladder of pixel sizes (1-32 m,
  4 steps per octave) -> `<preprocess>/low_alt/ladder/` (`g<gsd>.grey.npy` uint16 area means, the same composition as
  `read_box`; from 2 m also `g<gsd>.cfog.npy`, the level's CFOG with one stretch and one normaliser, uint8). Disk per
  100 km2: grey ~0.7 GB, cfog ~0.8 GB. Built in-process after whitening; a failure is logged, the partial folder removed, and
  `map_manifest.json` records `ladder: null`.
- `cfog.Reranker(ladder=, ladder_mode=)`: `grey` = windows cropped from the ladder (read replaced; same stretch and
  `cfog_t`), `cfog` = precomputed features straight into the NCC. The rerank pixel is rounded up to the ladder level
  (<= +19 %); windows lie on whole grid pixels and their true centre is used for the refined position (no bias). No level
  within one step -> the original reads. `read_box` split into `compose_box` + `stretch_box` (same numbers).
- `locate.py`: ladder memory-mapped in `load()` when `speed.json` `ladder.use` or env `GEOLOC_LOW_LADDER` is `grey` / `cfog`
  (missing ladder -> log line, original reads); `_preload()` loads the DEM tiles, the nadir / MaDCoW modules and each reader
  thread's map handles before READY (they used to load on the first frame); `trace["cfog_stats"]` = read / GPU split.
- `mapprep/q00_pyramid.py`: compression from `GEOLOC_PYR_COMPRESS` (`speed.json` `pyramid_compress`, now `none`).
- `code/pipeline_low.py` 1.1.0: the frame log line also prints the step seconds and the CFOG read / GPU split + source.

Checks (x86, CPU, synthetic 2 km map; `tests/low_alt`: 9 passed): a ladder crop on the grid equals `compose_box` exactly;
refine-pass rerank, true centre found and ranked first in every mode: read peak 0.960 / PSR 22.5 / 0.44 m vs grey 0.964 /
21.6 / 0.33 m (T = 200 m); read 0.951 / 29.1 / 0.62 m vs cfog 0.941 / 27.8 / 0.68 m (T = 280 m). Reader threads all hold
their map handles after `_preload`. Not checked here (no weights / CUDA on the build machine): full frames.

To do before switching it on: dev-set run with `GEOLOC_LOW_LADDER=grey` (then `cfog`) on the Jetson: answers, the frozen
rule's inputs (CFOG peak, PSR, margin), and the `cfog read / gpu` split in the log.

## 1.1.0 (2026-12-04): MaDCoW without torch, same answers

`prep_v2` runs MaDCoW (`GEOLOC_PREP_MADCOW=1`, the serve default from `constants.json`) on the new non-vendored
`low_alt/madcow_np.py` by default; `GEOLOC_PREP_MADCOW_IMPL=torch` selects the vendored `third_party/newprep/tirpp/madcow.py`
(unchanged). New modules `madcow_np.py`, `lbfgs_np.py`, `torch_numerics.py` are copies of high_alt 7.1.0's
`image_proc/tirpp/` files with only the imports changed (vendored `tirpp.geometry`, plain `cv2.remap` as the vendored
madcow.py, relative imports); `tests/high_alt/test_madcow_np.py::test_low_alt_copies_in_sync` keeps them identical.

Answers unchanged on the Jetson: on aarch64 the default numerics reproduce the Jetson torch wheel's float64 arithmetic,
so the warp's mesh, map_x, map_y and mask are bit-identical to the vendored madcow.py (checked under qemu cortex-a78ae
with the Dockerfile's wheel: `tests/jetson/madcow_bit_identical.py`; details in high_alt/CHANGELOG.md 7.1.0). The
optional frame cache key (`GEOLOC_PREP_CACHE`) now includes the implementation, so old cache entries are recomputed.

## 1.0.0 (2026-12-04): p1_pipeline (P1 @ 4f7a57d) ported to the Jetson

Source: the team's `p1_pipeline/` on branch `P1` @ 4f7a57d ("unified, all altitudes"; here it answers the frames
below the `altitude_router.py` split). Validated there on Python 3.11, numpy 1.26.4, opencv-contrib-python-headless
4.10.0.84, torch 2.8.0+cu126 (`docs/lock-x86_64-union.txt`, copied for reference).
Target: Python 3.10.12, numpy 1.26.4, opencv-contrib-python-headless 4.10.0.84, torch 2.8.0 / torchvision 0.23.0 (Jetson
wheels), rasterio 1.4.4, scipy 1.15.3, pyproj 3.7.1. The library versions the source was validated on are the target's
(apart from the Jetson torch build), so the gap is Python 3.11 -> 3.10 only.

Same algorithm, thresholds, constants, answer rule and numerics as the source. OpenCV 4.10 behaviour (remap rounding to
1/32 px) is what the source was validated on, so nothing was "fixed" (cf. high_alt's `cv_compat`, not used here).

Layout (mechanical: module layout inside the package kept):

| p1_pipeline `code/` | container_jetson `code/` |
|---|---|
| `geoloc/` | `low_alt/` |
| `constants.json`, `rule/frozen_R2na_x3.json` | `low_alt/constants.json`, `low_alt/rule/` (identical except the `source_dev_csv` metadata path, made relative; SHA-256 `61d8a18c...3568`, `94713c66...9c25`) |
| `mapprep/` (scripts `preprocess` runs) | `low_alt/mapprep/` |
| `preprocess` (script) | `low_alt/preprocess.py` (module), called by `code/preprocess` 7.1.0 after high_alt |
| `run` (serve protocol) | `code/run` + `altitude_router.py` (shared with high_alt) + new `code/pipeline_low.py` |
| `docs/` DECLARATIONS, PLATFORM_DIFFERENCES, PREPROCESS_README, DECISIONS, THIRD_PARTY.txt, licenses/ | `low_alt/docs/` (verbatim: they still use the source's names `geoloc/`, `code/constants.json`, `/data/models/samf`, ...) |
| `models/{samf,configA,thermal,torch,minima}/` | `models/low_alt/...` (mounted at `/data/models/low_alt`; see `models/README.md`) |
| `models/dem/` | `models/dem/` (shared with high_alt) |

Not ported (unreachable from `Localizer.load` / `Localizer.localize_one`, `preprocess`, and the four mapprep scripts it runs;
traced by import):
- `geoloc/thermal_prep_hook.py`: imported by nothing (the TP1 hook, replaced by `prep_v2`'s `GEOLOC_PREP_THERMAL`).
- `geoloc/netvlad_dinov2_embed.py`: imported by nothing (an experiment embedder).
- `geoloc/dinov2_vlad_embed.py`: imported only by `retrieval_model.get_embedder_cls` when `GEOLOC_RETRIEVAL_MODEL=dinov2`,
  which nothing here sets and `preprocess` strips from its children's environment. `retrieval_model.py` itself is kept
  (q02_tiles and run_with_configA use it); forcing that variable now raises `ModuleNotFoundError`.
- `geoloc/matchers/TEMPLATE.py`, `sift.py`, `minima_splg.py`, `minima_xoftr.py`: `constants.json` fixes the matcher to
  `minima_eloftr`; `matchers.load` imports only the module it is asked for. (`matchers/README.md` is kept verbatim and still
  lists them.)
- `mapprep/q01_queries.py`, `mapprep/q03_eval.py`: development evaluation (need the dev frames and truth); `preprocess`
  runs neither and nothing imports them.
- `harness_local/`, `README_FIRST.txt`, `docs/README_FOR_IMAGE_BUILDER.md` (the source zip's build notes: Python 3.11,
  its own layout; superseded by `container_jetson/README.md`), `code/requirements/` (copied to `docs/` for reference only;
  the image's pins are `container_jetson/requirements.txt`).
- Kept although not on the serve path, because a kept module still calls them: `third_party/uav_pipeline/pipeline/` (M1-M5,
  used by `uav_query.make_query` / its debug CLI) and `components/tad_upsampler/model.py` (`uav_query.load_tad`, only with
  `GEOLOC_TAD` on; `constants.json` sets it off).

### Changes, each with its check
1. `geoloc` -> `low_alt` everywhere outside `third_party/` and `docs/` (imports, `from geoloc import ...` in mapprep, and
   comments). Check: after reversing the rename and removing the header lines, `diff -r` against the source shows only the
   lines listed in 2-4 below.
2. Paths (`config.py`): `MAP` / `MODELS_ROOT` / `PREPROCESS_ROOT` / `IMAGES` read `GEOLOC_MAP_DIR` / `GEOLOC_MODELS_DIR` /
   `GEOLOC_PREPROCESS_DIR` / `GEOLOC_IMAGES_DIR` (the names `code/run` and high_alt use), default `$GEOLOC_DATA_ROOT/...`
   (default `/data`), so the per-folder variables win. `MODELS = <models>/low_alt`, `PREPROCESS = <preprocess>/low_alt`, new
   `DEM = <models>/dem`. `locate.py`: `CODE_DIR = low_alt/` (constants and rule moved in) and the DEM folder is `config.DEM`
   (the source's `<models>/dem`; `models` now means `<models>/low_alt`). mapprep: `common.REPO_CODE`, `learn_whiten`'s and
   `run_with_configA`'s sys.path entry = `code/` (two levels up). `uav_query.main --models` default -> `models/low_alt`
   (debug CLI). Check: arm64 image, folder overrides resolve in the parent and in a child launched with `env_for()`
   (`/tmp/MAP /tmp/M/low_alt /tmp/M/dem /tmp/P/low_alt`); `code/preprocess` on a synthetic map wrote the pyramid to
   `<preprocess>/low_alt/pyramid/` through the subprocess path.
3. `low_alt/preprocess.py` (from the `preprocess` script; same steps, flags, child environment, order, resume behaviour):
   - `env_for()` still strips every `GEOLOC_*` / `SAMF_*` / `NETVLAD_*` variable, then sets the source's set plus, new, the
     resolved `GEOLOC_MAP_DIR` / `GEOLOC_MODELS_DIR` / `GEOLOC_PREPROCESS_DIR`, so a child's `low_alt.config` names the
     same folders as the parent (the source stripped them: harmless at `/data`, wrong for local tests). Experiment switches
     (`GEOLOC_PREP_THERMAL`, `GEOLOC_RETRIEVAL_MODEL`, ...) are still stripped (checked).
   - the log function and log file come from `code/preprocess` (one `preprocess.log`; children's output appended as before);
     a failed step raises `RuntimeError` (source: `SystemExit`) so `code/preprocess` can carry on with high_alt's result;
     `map_manifest.json` gains `versions` (`low_alt.versions()`).
4. `__init__.py`: docstring (version, source, target, components, versioning rules), `__version__`, `versions()`.
   Every non-vendored module: one header comment line (version, source file, what changed).
5. Python 3.10: no change needed. Searched for `tomllib`, `ExceptionGroup` / `except*`, `typing.Self`, `datetime.UTC`,
   `StrEnum`, `TaskGroup`, `hashlib.file_digest`, `math.cbrt/exp2`, `operator.call`, `contextlib.chdir`, `match`
   statements, atomic regex groups, `itertools.batched`, `Path.walk`, `shutil.rmtree(onexc=)` and other 3.11+/3.12 APIs:
   none. `from __future__ import annotations` + `float | None` dataclass fields in `third_party/newprep/dem/ppt/dem_gate.py`
   are fine on 3.10. No numpy 2 API (`samf_embed.numpy_core_alias` is a no-op on 1.26.4, which has `numpy._core`).
   Vendored files: unchanged (`diff -r` against the source: identical).

### New outside low_alt/
- `code/pipeline_low.py` 1.0.0: `load()` = `low_alt.locate.Localizer().load()` (any exception: traceback to stderr, state None
  = no_match, the serve process keeps running); `localize_one()` applies `io.parse_row`'s conversions to the router's dict of
  strings (the router builds it exactly as `parse_row` does) and passes the router's image path, returns
  `(lat, lon, confidence)` or None; logs the answer, reason and time per frame. Nothing heavy at import time. stdout is
  redirected to stderr while low_alt runs (the source's `run` redirected it for the whole process).
- `code/preprocess` 7.1.0: high_alt, then low_alt; each failure logged with its traceback, the other still runs, exit 1
  if either failed. high_alt's part unchanged.
- `code/run` 1.2.0: docstring only.

### Shared process with high_alt (one serve process loads both)
- `Localizer.load()` sets `GEOLOC_PREP*`, `GEOLOC_PREP_THERMAL_CKPT`, `GEOLOC_CONFIGA_CKPT`, `SAMF_MATCHER_REPOS/WEIGHTS`,
  `TORCH_HOME` (= `<models>/low_alt/torch`), and `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` as defaults. high_alt reads none of
  them (it reads `PPT_DEVICE`, `PPT_REFINE_MIN_BLOCKS`, `HIGH_ALT_*`, `GEOLOC_*_DIR`) and does not use torch hub. No conflict.
- sys.path: low_alt adds `third_party/samf` (top-level `model`, `parser`), `<models>/low_alt/minima/repos/EfficientLoFTR`
  (top-level `src` and whatever else that checkout has at its root) at the front, and `third_party/newprep` (`tirpp`),
  `newprep/thermal` (`thermal_prep`, `restormer_arch`), `newprep/dem` (`dem_block`, `ppt`) at the end. high_alt imports only
  absolute `high_alt.*` names plus numpy / cv2 / torch / scipy / rasterio / pyproj, and the router loads high_alt first.
  No conflict (Python 3.10 has no stdlib `parser` module).
- Global torch state: none changed on this path (`load_tad`'s `torch.set_grad_enabled(False)` needs `GEOLOC_TAD` on;
  `q02_tiles`' `cudnn.benchmark` runs only in preprocess children). The CFOG reranker keeps a 4-thread pool for the life of
  the process.
- GPU memory: both pipelines stay resident on the 16 GB Orin (SAMF, DINOv2-B + LoRA, Restormer, ELoFTR here; Restormer and
  the coarse search in high_alt). **Not measured.**

### Verification (2026-12-04, x86 build machine, arm64 image `team5624-jetson:7.0.0` under qemu)
- `py_compile` of every file under `low_alt/` plus `pipeline_low.py`, `pipeline_high.py`, `altitude_router.py`, `run`,
  `preprocess` with Python 3.10.12: 71 files, 0 failures.
- Import of every ported module and of every vendored module the serve path loads lazily (newprep `nadir`, `tirpp.*`,
  `thermal_prep`, `restormer_arch`, `dem_block`, `ppt.*`, TAD model, M1-M5): all OK. The SAMF network fails only on
  `timm` (not in that image yet; dependencies are pinned separately).
- CPU smoke test on a synthetic map and frame (PREP v2 with MaDCoW and Wallis "match", north-up, 256 px query, polarity
  inversion, 8-bit frame, flat-field, multi-crop cut, texture, CRS round trip, CFOG rerank with 4 reader threads,
  `cfog_t` / `ncc_t`, answer rule, whitening fit): source `geoloc` and port `low_alt` give identical SHA-256 for every
  intermediate result on Python 3.10.12 (MaDCoW succeeded, no fallback).
- `code/run serve`, `GEOLOC_ALT_SPLIT_M=300`, empty models dir: READY; a 100 m row answers `no_match` from low_alt (load
  failed: no map; with a synthetic map and fake tile banks it got as far as building SAMF and failed on `timm`), an 800 m
  row `no_match` from high_alt (no map). Tracebacks on stderr, exit 0.
- `code/preprocess`: empty map -> both pipelines logged as failed, exit 1. Synthetic map -> high_alt prepared, low_alt
  pyramid built under `<preprocess>/low_alt/pyramid/`, SAMF tile step failed on `timm` (logged with the child's
  traceback), exit 1. `run_with_configA.py q02_tiles.py` swaps in `ConfigADinov2Embedder`; `learn_whiten.py` wrote
  whitening files from synthetic banks.

### Not yet checked (to do)
- Anything with the real weights (not on the build machine): end-to-end answers vs the source on its dev frames, and on the
  Jetson GPU (fp16 autocast in SAMF, cuFFT/cuDNN numerics).
- Per-frame time on the Orin NX at 15 W against the 30 s limit (`constants.json` has no `max_seconds`, so the guard is
  25.5 s); start-up time with both pipelines and the low_alt warm-up within the 10 min limit; GPU memory with both loaded.
- Preprocessing time and size for the whole map on the organisers' server (the source never measured whole-map mode).
- Packages for the serve path not in the base image (see the port report / `container_jetson/requirements.txt`): `timm`,
  `peft` (+ `transformers`, `accelerate`, `safetensors`, `huggingface_hub`), `tqdm` (imported by SAMF's `aggregation.py`,
  not stubbed), `einops`, and whatever the EfficientLoFTR checkout imports (`kornia`, `loguru`, `yacs` per the source lock).

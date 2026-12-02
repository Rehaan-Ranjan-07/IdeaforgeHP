# High-altitude pipeline (alt >= 1000 m)

Source: the "sobel3 / tile / fast" package of the high-altitude method (`ideaforge_sobel3_tile_fast`, its own README files: `README.md`,
`README_FAST.md`), the reference version of the high-altitude method. Its README reports 0.847 on the Rajasthan 290 development set with the tile rule
and 1.75 s per frame on a GPU; neither has been reproduced on the Jetson, and neither has been run on real frames with this port. The later
packages (frame cache `tmpl_cache`, fallback to coarse ranks 2..4, sigma-sized windows) are not part of the pipeline. Licences of everything below are **TO CONFIRM**.

## Map preparation (`code/map_prep/highalt_*.py`)

`code/preprocess` runs `python -m map_prep.highalt_prep` after the low-altitude steps. It reads `/data/map` and writes only under
`/data/preprocess/highalt/`:

| Output | What |
|---|---|
| `base/<name>.base.tif` | a map finer than 0.56 m averaged down to 0.56 m (plain k x k means); a coarser map gets no copy |
| `map_cache/<name>.x2.tif`, `.x4.tif`, `.x8.tif`, `<name>.cache.json` | the hashed shrunk copies the pipeline reads, and their manifest (SHA-256 of the map file and of every copy) |
| `maps.json` | the files the pipeline reads, in priority order (the base copy where there is one, else the map itself) |

`<name>` is the path of the map below `/data/map` with every run of non-alphanumeric characters replaced by `_` (two scenes called
`BAND.tif` in different folders stay apart). The pipeline verifies the SHA-256 of every file it reads against the manifest at start-up and
refuses a mismatch; it never falls back to an unverified map.

Contract (the same as the low-altitude steps): no arguments, no network, no manual step, deterministic (fixed averaging, sorted scan
order), resumable (a finished base copy and a cache that verifies are skipped; copies are written under a temporary name and a manifest only
exists once every copy is complete), logging to `/data/preprocess/preprocess.log`. `python -m map_prep.highalt_prep --verify` re-hashes
everything and changes nothing.

Reuse: the step shares `common.serve_support.map_files` (the map order) and `common.config` (the folders) with the low-altitude steps. It
does not reuse the low-altitude pyramid: that one is built with a different averaging and keeps different levels.

## The pipeline (`code/pipelines/high_alt/`)

`pipelines.high_alt.load()` returns a Localizer; `localize_one(image_path, meta, max_seconds=None)` answers one frame with a `Fix` (UAV position,
WGS84; confidence = the tile vote's share of agreeing tiles) or `None` (no_match: refused, nothing matched, or any failure). `code/run` sends every row
with `alt >= 1000` to it (`common.pipelines.BANDS`).

Per frame: read the 16-bit frame, `Preprocessor` (Restormer, MaDCoW + Wallis, mapped back to the raw grid), then the source package's `Locator`:
coarse CFOG (Sobel 3) FFT search over the +-5 km square around `lat_sc` / `lon_sc`, precise check of coarse rank 1 (+-60 m, 11 turns), +-250 m re-check, tilt
refinement with DEM terrain, height sweep (10 to 50 C), 3 x 3 tile vote (answer iff at least 4 of 9 tiles land within 2 sigma). When rank 1 is refused the frame is
no match: there is no fallback to coarse ranks 2 to 4. Every setting is in `constants.json` (`run_tile_sh` = what the source's run script passed,
`run_frame_defaults` = what its defaults gave for the rest). The tile vote's tolerance is 2 sigma, sigma = `sqrt(8^2 + (3 h / fx)^2)` from the row's own `alt` and intrinsics.

Layout: `ppt/` is the source package's core, moved (its imports are relative, so it is `pipelines.high_alt.ppt` and can never meet the other package
called `ppt`, `third_party/newprep/dem/ppt`; `tests/test_high_alt_pipeline.py` imports both in one interpreter).

### Reused from the low-altitude code, not copied again
- Restormer + ThermalPrep, `tirpp` (MaDCoW, Wallis, `robust_normalize`), `nadir.invert_map`, `camera_maps.npz`: `third_party/newprep`, loaded by
  `ppt/preprocess` (glue only). The checkpoint is read by the vendored loader; this glue passes no loader options.
- `DEM`, `DemGate`: `third_party/newprep/dem/ppt`, loaded by `uav_prep/newprep_dem.py`. `RampDemGate` (the source's altitude ramp 400 to 800 m) is added
  there as an extension of the vendored `DemGate`, so there is one `DemGate`.
- `map_prep/highalt_map_cache.py` (the hashed copies) and `map_prep/highalt_bands.py` (`visible_bands`) serve both the preparation and the map reader.

### DEM
The Copernicus GLO-30 tiles under `/data/models/dem` are used by this pipeline only (the low-altitude pipeline never uses a DEM). High_alt has its own
setting (`constants.json` `serve.dem_folder`) and never reads or sets `GEOLOC_PREP_DEM` or any `prep_v2` state, because both pipelines share one process.
With no tile there, the pipeline logs it and runs the source's no-DEM mode: the metadata altitude is the height above ground (flat ground), there is no
height gate and no terrain in the tilt refinement; it does not fail.

### Per-image rule
Audited: the only state that outlives a frame is read-only (map reader, DEM tiles, weights) or a pure function of its key (Gaussian kernels, log-Gabor
banks, device choice, speed flags, the CFOG kernel, the coarse search's GPU duty); the package keeps no frame cache. The thread of
`serve.overlap_prep` lives for one frame: it works on that frame's own image and row and is joined before the answer.
`tests/test_high_alt_pipeline.py` fails if a new module-level mutable appears. Nothing is written outside `/tmp` at serve.

### Time
The package's Locator has no time limit of its own and one chain per frame (no fallback candidates), so the Localizer adds no guard; `max_seconds` of
`localize_one` is part of the pipeline interface and is not used here.

Measured on the test Orin NX (15 W mode, 2 Dec 2026, development frames, through the harness). A frame is, in order: pre-processing about 5 to 6 s
(Restormer 2.3 s on the GPU in FP32; MaDCoW's two L-BFGS solves 2.2 to 3.1 s on one CPU core; the inverse map 0.25 s), map features 2 to 3 s, the paced
coarse scoring loop 4 s (2000 m) to 15 s (1015 m), then precise check, height sweep and tile vote 5 to 7 s. The frames just above the 1000 m split are
the slow ones (the coarse grid is largest there).

The source's `prefetch` (pre-process frame k+1 while frame k is matched) cannot apply at serve: there is one frame at a time. Instead
`constants.json` `serve.overlap_prep` (true) runs two parts of the SAME frame side by side (`localizer.py` `_locate_overlapped`): after Restormer, the
CPU half of the pre-processing (`Preprocessor.warp`: MaDCoW, Wallis, back to the raw grid) runs in a thread while the calling thread prepares the map
side of the coarse search (`Locator.prepare_coarse` -> `area.bands_map_side`: search window, height bands, map features, spectra), which needs the
metadata row and the frame's size but no pixel. The coarse search uses a prepared map side only when it was prepared for exactly its own frame geometry
(`area._bands_key`), and otherwise works it out itself. Each part computes what it computed before from the same inputs, so answers do not change:
`tests/golden_test_high_alt_map_side.py` (needs torch, marked `gpu`) checks the coarse candidates bit for bit, and on 18 development frames at
1000 to 2009 m all 18 answers were identical with a mean of 22.2 s per frame instead of 24.9 s and 1 frame over 30 s instead of 5 (the one left was
the first frame after start-up). `false` gives the source's order.

### GPU pacing of the coarse search
The coarse scoring loop (`ppt/search/area.py` `score_map_gpu_t`, and the map spectra before it) is seconds of unbroken full-grid FFTs and
multiply-accumulates. On the test Orin NX (15 W mode) that sustained GPU memory traffic resets the board about one second into the loop, on the first
high-altitude frame of every run. A plain 512 MB tensor copy in a loop, with none of our code, resets it the same way; a compute-only GPU load does not;
and the same frame answers correctly when the GPU is held to about half load. `ppt/pace.py` therefore rests the GPU inside that loop: after each FFT
and each multiply-accumulate it waits for the queued work and sleeps so that the GPU works for `constants.json` `serve.coarse_gpu_duty` of the wall
time. It only waits and sleeps, so answers are the same at every value; the cost is time.

- `0.5` (the value set): the GPU rests as long as it works, the load level that survived on the test board; the scoring loop takes about twice as long.
- `1.0`: not paced (no synchronisation, no sleep), the source package's behaviour.

Measured on the test board (2 Dec 2026): `0.5` survives whole runs. Its cost is not small: during the paced phase the GPU sits at about 55 % and the
process at about 5 % of a core, and that phase lasts about 4 s at 2000 m, 8 s around 1400 m and 15 s at 1015 m, so about half of that is rest (2 to
7 s per frame). A higher value has not been tried on the board. Not known: whether a board without the fault needs the pacing at all; if the evaluation
board does not, `1.0` is the faster setting.

### Weights and data expected
`/data/models/thermal/restormer_thermal_merged.pth` (the low-altitude thermal weight, the same file), `/data/models/dem/*.tif` (optional, see above),
and from preprocessing `/data/preprocess/highalt/{maps.json, base/, map_cache/}`.

Not verified: any GPU, the Jetson, the real weights, a real map or real frames. Licences: TO CONFIRM.

# High-altitude pipeline (alt >= 500 m)

Source: the "sobel3 / tile cache / sigma" package of the high-altitude method (its own README files: `README.md`, `README_CACHE.md`,
`README_FAST.md`, `README_TILE_CACHE_SIGMA.md`). That package says it has not yet been run on a GPU or on real frames; neither has this
port. Licences of everything below are **TO CONFIRM**.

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
with `alt >= 500` to it (`common.pipelines.BANDS`).

Per frame: read the 16-bit frame, `Preprocessor` (Restormer, MaDCoW + Wallis, mapped back to the raw grid), then the source package's `Locator`:
coarse CFOG (Sobel 3) FFT search over the +-5 km square around `lat_sc` / `lon_sc`, precise check (+-2 sigma, 11 turns), +-8 sigma re-check, tilt
refinement with DEM terrain, height sweep (10 to 50 C), 3 x 3 tile vote (answer iff at least 4 of 9 tiles land within 2 sigma), and when rank 1 is
refused, coarse ranks 2 to 4 with a quick tile vote first. Every setting is in `constants.json` (`run_tile_sh` = what the source's run script passed,
`run_frame_defaults` = what its defaults gave for the rest). Sigma is `sqrt(8^2 + (3 h / fx)^2)` from the row's own `alt` and intrinsics.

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
banks, device choice, speed flags, the CFOG kernel). The frame cache `FLAT_CACHE` is per photo: reset at the start of `locate_area` and after every frame.
`tests/test_high_alt_pipeline.py` fails if a new module-level mutable appears. Nothing is written outside `/tmp` at serve.

### Time guard
The source has no time limit of its own. `timed.TimedLocator` leaves a fallback candidate out when the time left cannot cover a chain as long as everything
the frame has used so far (budget 0.85 x 30 s, `serve.time_budget_fraction`). It only looks at this frame's clock. The threshold is a guess to tune on the Jetson.

### Weights and data expected
`/data/models/thermal/restormer_thermal_merged.pth` (the low-altitude thermal weight, the same file), `/data/models/dem/*.tif` (optional, see above),
and from preprocessing `/data/preprocess/highalt/{maps.json, base/, map_cache/}`.

Not verified: any GPU, the Jetson, the real weights, a real map or real frames. Licences: TO CONFIRM.

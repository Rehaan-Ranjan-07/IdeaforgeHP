# High-altitude pipeline (alt >= 500 m)

Source: the "sobel3 / tile cache / sigma" package of the high-altitude method (its own README files: `README.md`, `README_CACHE.md`,
`README_FAST.md`, `README_TILE_CACHE_SIGMA.md`). That package says it has not yet been run on a GPU or on real frames; neither has this
port. Licences of everything below are **TO CONFIRM**.

## Map preparation (this part: `code/map_prep/highalt_*.py`)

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

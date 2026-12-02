# New preprocessing (for SAMF, Swin version: 256 px)

Replaces A's query preprocessing (M1–M4 + north-up rotation + pooling) with pipeline B's geometry, and extends A's
satellite tiles. All settings are in `config.py` (`PrepConfig`); for SAMF-DINOv2 set `out_px=252`.

**Status: built, syntax-checked, not run yet.** Run `check_pairs.py` before using it.

## UAV frame → query (`uav.py`, `UavPrep`)

1. Read the raw 16-bit frame.
2. *(off)* flat-field / denoise — placeholders, to be tested.
3. Camera model from the metadata (`cam_fx … cam_k3`): full OpenCV lens model (B's `camera.py`).
4. Attitude: raw yaw / pitch / roll + B's fixed mounting. **No learned values** from B's `camera_calib.json`
   (on the new dataset they made things worse: 47 % → 25 % within 1σ, `results/sample150`).
5. Height above ground = `alt + alt_takeoff_pt_dem − DEM ground` (Copernicus tiles in `dem/`). No ×1.0566.
6. Flatten in **one** resample (B's `rectify`): straight down, map grid north, at the camera's own ground pixel
   (`gsd = height ÷ fx`); rays more than 60° off straight down are masked.
7. Pick the **largest tile size** (160 … 3620 m) whose square around the footprint centre is ≥ 80 % real ground.
8. Crop that square, stretch 1–99 % over real pixels (no-data = 0), resize to 256 × 256.

Returns: the query (+ optional rotated copies), its mask, the tile size, gsd, and the drone offset
(crop centre − drone, map metres): a match at map point (x, y) puts the drone at (x − off_e, y − off_n).

## Map → tiles (`tiles.py`)

Map grid, north-up; sizes 160 … 3620 m (×1.41); step 0.4 × size; tiles with > 50 % no-data dropped; each tile read
straight to 256 px with area averaging, stretched 1–99 %. `cut()` makes one tile and is used by both the grid and
the check.

    python -m prep.tiles --map BAND.tif --meta metadata.csv --count-only

## Check (`check_pairs.py`)

Query next to the same-size satellite tile at the **true** position, plus the leftover offset (B's CFOG, headings
±12°). Truth is used only here.

    python -m prep.check_pairs --images <dir> --meta <metadata.csv> --map <BAND.tif> --out results/prep_check --n 30

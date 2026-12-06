# Preprocessing pipeline (one entry point)

```
low_alt (default, --order restormer_first):  sensor fix -> Restormer -> MaDCoW -> DEM   (every altitude)
--order madcow_first (the high_alt order):   sensor fix -> MaDCoW -> Restormer -> DEM
```
The order is fixed; up to low_alt 3.4.0 it switched on the frame's `alt` at 500 m.
`sensor fix` = devignette + destripe with `weights/camera_maps.npz`. It always runs on the raw 320x256 grid,
because stripes follow sensor columns and the vignetting maps are per sensor pixel.
(`--high-no-sensor-fix` skips it in the madcow_first order.)

## Run
```
pip install -r requirements.txt
python main.py --images RAW_DIR --meta metadata.csv --out OUT_DIR
```
Options: `--dem dem_tiles/` (Copernicus DSM .tif; empty folder = flat ground), `--order restormer_first`,
`--device cuda`, `--frames a.png b.png`, `--limit N`, `--no-wallis`, `--tta`, `--save-warped`.

The `branch` column of the log says which order ran: `low` = restormer_first, `high` = madcow_first.

From Python:
```python
from main import Preprocessor
pp = Preprocessor()                       # loads Restormer weights, camera maps, DEM once
out = pp.process(raw16, meta_row)         # raw 320x256 uint16 + one metadata row (dict)
out["ortho"], out["ortho_wallis"], out["mask"], out["branch"], out["window"], out["times_ms"]
```

## Outputs (OUT_DIR)
| path | content |
|---|---|
| `ortho/` | north-up ortho, 16-bit, real pixels 1..65535, no data 0 (retrieval tile, no Wallis) |
| `ortho_wallis/` | same ortho after Wallis (match tile) |
| `mask/` | 255 = real ground. Use this mask, never `== 0` |
| `preprocess_log.csv` | branch, alt, DEM height and mode, day/night, ortho grid (gsd, col0, row0), time per stage |
| `warped/`, `maps/` | MaDCoW frame and its maps (with `--save-warped`) |

## Folder
```
main.py                       entry point (Preprocessor + CLI)
weights/                      restormer_thermal_merged.pth, camera_maps.npz
thermal_prep.py, restormer_arch.py
tirpp/                        MaDCoW warp, Wallis
dem_block.py, ppt/            DEM block / orthorectification (MaDCoW maps composed: one resampling)
dem_tiles/                    put the DEM tile(s) here
metadata_d1_example.csv       metadata format example
```

## Tested
* Both branches end to end on synthetic raw frames rendered through the real lens and attitude of two d1
  metadata rows (250 m and 1,200 m): output ortho vs an ortho made straight from the raw frame,
  NCC 0.965 / 0.987, shift under 0.7 px, no zero pixel inside the mask.
* CPU timing (no GPU here): Restormer ~9-11 s per frame on CPU; MaDCoW 0.5 s (first frame per camera ~4 s,
  warper built once); DEM ~80 ms; Wallis ~3 ms. On a GPU the Restormer step is much faster.
* Not tested on real frames or with a real DEM tile. Before the final run, run the 500 d1 frames and check the
  score against the earlier altitude-switched run (0.7266).
* Not tested on real frames or with a real DEM tile. Before the final run, run the 500 d1 frames and check the
  score against the earlier altitude-switched run (0.7266).

## CLAHE (removed in low_alt 4.0.0)
Removed by user decision (6 Dec): the chain ends with MaDCoW + Wallis, then the DEM block; there is no `ortho_clahe/` and no
`--no-clahe` / `--clahe-clip` / `--clahe-blend`. `tirpp/enhance.py::clahe` stays in the vendored file but is not called. History:

low_alt 3.0.0 (final order): Wallis is part of the MaDCoW step and CLAHE runs last, on the Wallis output: low branch Restormer -> MaDCoW + Wallis
-> CLAHE, high branch MaDCoW + Wallis -> Restormer -> CLAHE (PATCHES.md). Originally CLAHE ran on the frame AFTER denoising (Restormer) and MaDCoW, in both altitude branches, and is remapped to ortho
in the same single DEM/ortho step. Output: `ortho_clahe/` (next to `ortho/` and `ortho_wallis/`, which are unchanged).
`--no-clahe` turns it off; `--clahe-clip` (2.0) and `--clahe-blend` (1.0) tune it.
Measured on 3 d1 frames it strongly raises contrast/gradient and also amplifies residual noise (most at high altitude),
so A/B it with the matcher. `tirpp/enhance.py::clahe` no longer needs `denoise.fill_invalid`.

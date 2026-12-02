# Vendored code

Note: this folder now lives at `code/third_party/` (moved from `geoloc/third_party/`). References below to `geoloc/` modules now mean the later `code/uav_prep/` and `code/retrieval/` modules. Licence status of each component is TO CONFIRM per the team declarations.

Copied from the team's UAV-pipeline repository (branches and commits named
below). Code is unchanged: the only edits are to comments and docstrings, where
personal names were replaced by "the team's" (the AST without docstrings is
identical to the source for the 3 touched `.py` files; all other files are
byte-identical). Upstream licence and author notices are kept. Do not edit these
files; put changes in `geoloc/uav_query.py` or `geoloc/samf_embed.py`.

One deliberate code edit: `newprep/thermal/thermal_prep.py` loads the Restormer
checkpoint with `weights_only=True` (restricted unpickler: tensors and plain
containers only, no code execution) instead of `False`. The values loaded are the
same for a checkpoint that holds only tensors and dicts. Both altitude pipelines
use this loader. If the checkpoint ever fails to load with `True`, do not switch
back silently: re-save it as a plain state dict.

## uav_pipeline/ — branch `pre-processing-UAV-image-pipeline` @ 1a493e2

Only the files the serve path runs, at the same relative paths:

| File | Role |
|---|---|
| `pipeline/m1_calibration/calib_from_csv.py` | lens model for `nadir.py`, fitted from the row's `cam_*` columns |
| `pipeline/m2_tilt/tilt.py` | yaw/pitch/roll -> tilt, tilt direction |
| `pipeline/m3_nadir/nadir.py` | undistort, rotate to nadir, 320x320 crop |
| `pipeline/m3_nadir/nadir_runner.py` | runs `nadir.py` and keeps its matrices |
| `pipeline/m4_offset/offset.py` | image centre vs drone, in metres |
| `pipeline/m5_rescale/rescale.py` | resize to 0.28 m/px with TAD x2 passes |
| `components/tad_upsampler/model.py` | TAD encoder/decoder |

Weights: `models/tad_x2_epoch13.pth` = that branch's
`components/tad_upsampler/checkpoints/tad_x2_epoch13.pth`.

Two things are substituted at run time, without changing a file:

- `rescale.tad_pass` is replaced by `uav_query._tad_tiled`. The original runs
  one pass on the whole image; at 600 m and above that needs tens of GB.
  The tiled pass gives the same image up to tile seams.
- `offset.offset_fields` is not called. It reads `lat_gtruth`, which the
  evaluation rows do not have (metadata.schema.json). `uav_query` uses
  `TileGeometry` directly.

## samf/ — branch `samf` @ c83185f

`SAMF/parser.py` and `SAMF/model/`. Training-only imports (`transformers`,
`googledrivedownloader`, `faiss`, `einops`) are stubbed by
`samf_embed._load_net` when they are not installed; inference never calls
them.

Weights: `models/samf_best_model.pth` (sha256 61c7d1c3e0be47f7…), the team's
Thermal-UAV-Paired checkpoint, the same file as the mid-eval submission.

## newprep/ — the "newpreprocessing" folder (PREP v2), copied verbatim

Used only when `GEOLOC_PREP=v2` (see `docs/PREP_V2.md`). Do not edit these files; changes go in `geoloc/prep_v2.py`.

| File | From | Role |
|---|---|---|
| `nadir.py` | `madcow_saved_maps/code/nadir.py` | Flat-ground orthorectifier with the full calibrated lens model; `to_nadir`, `invert_map` are imported (loaded as module `newprep_nadir`; its CLI and pandas are not used) |
| `tirpp/madcow.py`, `geometry.py` | `madcow_saved_maps/code/tirpp/` | MaDCoW content-aware warp (imported only with `GEOLOC_PREP_MADCOW=1`). Changed here, 2 Dec 2026: `solver="numpy"` (the default) runs the two L-BFGS solves in numpy with the gradients written out, no torch; `solver="torch"` is the source's code, unchanged, kept as the reference |
| `tirpp/enhance.py` | same | `robust_normalize`, `adaptive_wallis`. `clahe` there imports a `denoise` module that is not vendored and is never called |
| `tirpp/__init__.py` | same | package marker |
| `thermal/thermal_prep.py`, `restormer_arch.py`, `camera_maps.npz`, `README.txt` | `restormer_deploy/` | ThermalPrep (devignette, destripe, Restormer). **`restormer_thermal_merged.pth` (100 MB) is NOT vendored**: set `GEOLOC_PREP_THERMAL_CKPT` |
| `README_madcow_saved_maps.md` | `madcow_saved_maps/README.md` | the source package's own notes |
| `dem/dem_block.py`, `dem/ppt/*.py` | `DEM 2/DEM 2/` | DEM gate: `DemBlock.heights` is the only entry used (loaded from `geoloc/prep_v2.py` when `GEOLOC_PREP_DEM` is set); the terrain-ortho code in it is vendored but not called |

The DEM tile itself is data, not code: `data/dem/` (Copernicus GLO-30, N27 E071).
`nadir.py` sha256 starts `5e1d9bf0a3e884b2`, identical to the source copy.

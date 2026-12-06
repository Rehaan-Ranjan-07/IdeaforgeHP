# Vendored code

Copied verbatim from the team repo
the team's internal repository. Do not edit these
files; put changes in `geoloc/uav_query.py` or `geoloc/samf_embed.py`.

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
| `nadir.py` | `madcow_pkg/code/nadir.py` | Flat-ground orthorectifier with the full calibrated lens model; `to_nadir`, `invert_map` are imported (loaded as module `newprep_nadir`; its CLI and pandas are not used) |
| `tirpp/madcow.py`, `geometry.py` | `madcow_pkg/code/tirpp/` | MaDCoW content-aware warp (needs torch; `madcow.py` is imported only with `GEOLOC_PREP_MADCOW=1` and, since low_alt 1.1.0, `GEOLOC_PREP_MADCOW_IMPL=torch`; the default is the non-vendored `low_alt/madcow_np.py`, which uses this `geometry.py`) |
| `tirpp/enhance.py` | same | `robust_normalize`, `adaptive_wallis`. `clahe` there imports a `denoise` module that is not vendored and is never called |
| `tirpp/__init__.py` | same | package marker |
| `thermal/thermal_prep.py`, `restormer_arch.py`, `camera_maps.npz`, `README.txt` | `restormer_pkg/` | ThermalPrep (devignette, destripe, Restormer). **`restormer_thermal_merged.pth` (100 MB) is NOT vendored**: set `GEOLOC_PREP_THERMAL_CKPT` |
| `README_madcow_saved_maps.md` | `madcow_pkg/README.md` | the source package's own notes |
| `dem/dem_block.py`, `dem/ppt/*.py` | `dem_pkg/` | DEM gate: `DemBlock.heights` is the only entry used (loaded from `geoloc/prep_v2.py` when `GEOLOC_PREP_DEM` is set); the terrain-ortho code in it is vendored but not called |

The DEM tile itself is data, not code: `data/dem/` (Copernicus GLO-30, N27 E071).
`nadir.py` sha256 starts `5e1d9bf0a3e884b2`, identical to the source copy.

## final_prep/ and samf_d1/ (low_alt 2.0.0, from the `final_low_jet` package)

`final_prep/` = `code/preprocess/` (finalised UAV preprocessing, `PATCHES.md` there) without weights, caches and the example CSV. One file differs:
`tirpp/madcow.py` is a shim onto `low_alt/madcow_np.py` (torch-free, Jetson-bit-exact) instead of the delivered torch implementation.
low_alt 2.2.0 (6 Dec 2026): `main.py` and `tirpp/enhance.py` re-taken from the 6 Dec package (CLAHE after Restormer + MaDCoW, extra output
`ortho_clahe`; `clahe` no longer imports `denoise`); see `final_prep/PATCHES.md`.
low_alt 2.5.0: `main.py` + new `map_recover.py` (DIS fallback when MaDCoW's warp map is missing; code from `newprep/nadir.py`, verbatim);
see `final_prep/PATCHES.md`. `bridge.py` NAMES gains `map_recover`.
low_alt 3.0.0: `main.py` final order, Wallis inside the MaDCoW step and CLAHE last (`final_prep/PATCHES.md`).
`samf_d1/` = `kit/ours/d1/` inference files only: `samf_d1_embed.py`, `samf_dinov2/{model,parser.py}`, `dinov2-base/config.json` (training, test and dataset scripts left out).

## b_backend/ (low_alt 2.1.0; index build added in 2.4.0, from the 6 Dec `final_low_jet` package, code.tar sha256 c55aa729...)

`samf_cfog/` = `kit/theirs_current/code/samf_cfog/` (B's code; two docstring/comment lines differ, see CHANGELOG 2.1.0) and `worker.py`.
2.4.0 adds, byte-identical: `samf_cfog/SAMF-work/` (the D1 model code `pipeline/embedder.py` loads, whole folder),
`samf_cfog/models/dinov2-base/config.json`, and `samf_cfog/scripts/final_pipeline.py` (= `kit/theirs_current/scripts/final_pipeline.py`;
from this place its `CODE` resolves to `samf_cfog/`). `low_alt/b_index.py` runs them from `code/preprocess`.
3.0.1: `samf_cfog/pipeline/embedders.py` `_build_lora_dinov2` loads DINOv2 from `<TORCH_HOME>/hub/facebookresearch_dinov2_main` with `source="local"`
instead of `torch.hub.load("facebookresearch/dinov2", ...)`, which contacts github.com (the only change to `samf_cfog/`; see CHANGELOG 3.0.1).
2.5.0 adds `circle_index.py` (ours, not vendored: the per-frame circle export and `CircleIndex`); `worker.py` builds its indexes with
`circle_index.make_index`. `samf_cfog/` unchanged by 2.5.0.

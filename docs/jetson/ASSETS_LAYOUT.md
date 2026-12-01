# Assets layout

The repository holds code only. Everything the code reads from `/data` lives
in an assets folder outside the repo (for example `~/jetson_assets`), passed to
the kit wrapper as `ASSETS=...` (`docs/JETSON_SETUP.md`). The harness mounts
each subfolder at the fixed container path below. `scripts/jetson_check.sh
--assets DIR` checks the layout against `docs/jetson/assets_manifest.txt`
(required and optional paths).

Competition data (map, frames, truth) is for this competition only: never
commit it, never upload it, delete it afterwards.

| Folder in the assets folder | Mounted at | Read by | Pipeline |
|---|---|---|---|
| `models/samf/samf_best_model.pth` | `/data/models/samf/` | `retrieval/samf_embed.py`, loaded by `pipelines/low_alt/locate.py` at start-up; `map_prep/sat_tiles.py` when tiling | low (and preprocess) |
| `models/configA/ckpt_best.pth` | `/data/models/configA/` | `retrieval/configa_dinov2_embed.py` (env `GEOLOC_CONFIGA_CKPT`, set by `locate.py` and `code/preprocess`) | low (and preprocess) |
| `models/torch/hub/` (DINOv2 code `facebookresearch_dinov2_main/`, `checkpoints/dinov2_vitb14_pretrain.pth`, `trusted_list`) | `/data/models/torch/hub/` (`TORCH_HOME=/data/models/torch`) | `torch.hub.load("facebookresearch/dinov2:main")` in `configa_dinov2_embed.py`. Must be complete, or torch tries the network | low (and preprocess) |
| `models/minima/repos/EfficientLoFTR/`, `models/minima/weights/minima/minima_eloftr.ckpt` | `/data/models/minima/` | `pipelines/low_alt/matchers/minima_eloftr.py` (env `SAMF_MATCHER_REPOS`, `SAMF_MATCHER_WEIGHTS`) | low |
| `models/thermal/restormer_thermal_merged.pth` | `/data/models/thermal/` | thermal cleanup `third_party/newprep/thermal/thermal_prep.py`, reached from `uav_prep/prep_v2.py` (low) and the high-altitude preprocessing glue; loaded with `weights_only=True` | low and high |
| `models/dem/*.tif` | `/data/models/dem/` | `pipelines/high_alt/localizer.py` (`serve.dem_folder = "dem"`). Public data (Copernicus GLO-30): declare it | high only |
| `models/samf/tad_x2_epoch13.pth` | `/data/models/samf/` | optional TAD upsampler; if absent, area-average pooling is used (what `GEOLOC_TAD=off` does) | low (and preprocess), optional |
| `map/` (GeoTIFF scenes, any depth, `BAND_META.txt` beside them) | `/data/map` (read-only) | input of `code/preprocess`; at serve, the low pipeline (full-resolution windows) and the base copies of the high pipeline | both |
| `preprocess/pyramid/`, `preprocess/samf/tiles/`, `preprocess/cfga/tiles/`, `preprocess/whiten/` | `/data/preprocess` (read-only at serve) | written by `code/preprocess`; read by `common/serve_support.py`, `pipelines/low_alt/locate.py`, `retrieval/whiten.py` | low |
| `preprocess/highalt/` (`base/`, `map_cache/`, `maps.json`) | `/data/preprocess/highalt` | written by `python3 -m map_prep.highalt_prep` (the last step of `code/preprocess`); read and re-hashed by `pipelines/high_alt` at start-up | high |
| `dataset/images/`, `dataset/metadata.csv` | `/data/dataset` (one image at a time, staged by the harness) | the harness `--dataset` | both |
| `dataset/ground_truth_kit.csv` | not mounted | `--ground-truth` of the harness (scoring only) | |
| `dataset/split_low_alt_lt500m.txt`, `split_high_alt_ge500m.txt` | not mounted | file names by altitude band (`alt` < 500 m, >= 500 m), for testing each pipeline on its own | |

The prebuilt `preprocess/` banks cover the development area only; use them to
test speed and accuracy on the development frames, not with another map.

Rules for the folder itself:

- Keep it outside the repo and do not symlink it into the repo: a Docker bind
  mount cannot follow a symlink that leaves the mounted folder.
- Symlinks inside one mounted folder that stay inside it (for example
  `dataset/images` pointing at `dataset/all_images`) are fine for the
  harness, which reads the host path and copies each image. `jetson_check.sh`
  fails on a symlink that leaves its folder.
- The container sees `/data/models`, `/data/map` and `/data/code` read-only;
  `/data/preprocess` is writable only while `code/preprocess` runs.

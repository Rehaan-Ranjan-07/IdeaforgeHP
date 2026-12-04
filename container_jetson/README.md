# container_jetson

Jetson Orin NX 16 GB (15 W) submission, following the team kit (`interface/SPEC.md`) as confirmed by ideaForge
(Discord, 30 Nov): `run serve` protocol, `code/preprocess`, 10 min start-up, same setup on the GPU server.

Platform: JetPack 6.x / L4T R36.4, Ubuntu 22.04, Python 3.10, CUDA 12.6, cuDNN 9.3, TensorRT 10.3 (JetPack 6.0 and 7 not compatible).

## Code status
- `code/run` (run 1.2.0): serve protocol; every metadata row goes through `code/altitude_router.py` (1.0.0):
  `alt >= GEOLOC_ALT_SPLIT_M` (default **300 m, placeholder**) -> high-altitude pipeline, else low-altitude pipeline.
- High-altitude pipeline: `code/high_alt/` **7.0.0** = `code_v7_fast` ported to the Jetson stack (same settings as its
  `run_tile.sh`). Versions, module moves, every change and its check: `code/high_alt/CHANGELOG.md`.
- Low-altitude pipeline: `code/low_alt/` **1.0.0** = p1_pipeline (`aquibvishesh` @ 4f7a57d, `geoloc/`) ported unchanged in
  method and constants (Python 3.11 -> 3.10; imports and paths only), via `code/pipeline_low.py` (1.0.0). Changes, what was
  dropped, checks and open risks: `code/low_alt/CHANGELOG.md`. Needs its weights in `models/low_alt/` (not here yet) and
  extra packages (timm, peft, ...) in the image; without them it logs the error and its frames answer `no_match`.
- **Not yet run on a Jetson.** Checked on x86 with the exact target library versions (CPU torch): see the changelog.

## Layout (the team folder of the kit)
- `Dockerfile`, `requirements.txt`, `gpu_check.py`: the team image = environment only, built `FROM uav-geoloc-base:jp6-arm64`
  (pinned torch 2.8.0 / torchvision 0.23.0 Jetson wheels, numpy 1.26.4, OpenCV 4.10; `requirements.txt` pins scipy
  1.15.3, rasterio 1.4.4, pyproj 3.7.1 and their dependencies; offline env).
- `code/` (mounted at `/data/code`):
  - `run`: entry point (`/data/code/run serve`). Prints `READY`, then one `RESULT,...` line per metadata row, 30 s each.
  - `preprocess` (7.1.0): no arguments; reads `/data/map`, writes `/data/preprocess/high_alt/` (map base copies, hashed map
    cache, `manifest.json` with format and component versions), then `/data/preprocess/low_alt/` (pyramid, SAMF and Config A
    tile banks, whitening, `map_manifest.json`; needs CUDA) and `preprocess.log`. One failing pipeline does not stop the
    other; exit 1 if either failed. ideaForge runs it on the GPU server.
  - `altitude_router.py`, `pipeline_high.py` (adapter -> `high_alt/runner/serve.py`), `pipeline_low.py` (adapter ->
    `low_alt/locate.py`).
  - `high_alt/`: `common/` (device, scoring, speed flags), `map_prep/` (map preprocessing + map/DEM readers),
    `image_proc/` (frame preprocessing, camera model, flattening), `runner/` (localisation + serve adapter).
  - `low_alt/`: the source package's modules (`locate.py` = per-frame Localizer, `prep_v2.py`, `cfog.py`, embedders,
    `matchers/minima_eloftr.py`, ...), `constants.json`, `rule/`, `mapprep/` (preprocess steps), `third_party/` (vendored,
    verbatim), `docs/` (the source's declarations, platform notes, licences).
- `models/` (mounted at `/data/models`, not committed):
  - `high_alt/weights/`: `camera_maps.npz`, `restormer_thermal_merged.pth` (from `code_v7_fast`, SHA-256 checked).
  - `low_alt/`: `samf/`, `configA/`, `torch/` (DINOv2 hub cache), `thermal/`, `minima/` (**still to add**; list in
    `models/README.md`).
  - `dem/` (shared by both pipelines): Copernicus GLO-30 tiles cropped to the region (**still to add**; without them the pipeline runs without the
    DEM gate and logs a warning). Declare in the report.
- `tests/high_alt/`: v7's tests ported to the new layout, plus tests for the port (not frozen). See its README.
- `scripts/sync_shared.sh`: copies `../shared/` into `code/`. Not used: the Jetson code lives here in `code/`.

`code/` and `models/` are mounted at run time, not baked into the image; `tools/freeze.py` packs them with the image into `frozen/`.

## Settings for local tests (defaults are the evaluation's)
- Folders: `GEOLOC_MAP_DIR`, `GEOLOC_PREPROCESS_DIR`, `GEOLOC_MODELS_DIR`, `GEOLOC_IMAGES_DIR`, `GEOLOC_SCRATCH_DIR`,
  `GEOLOC_PREPROCESS_LOG`.
- Router: `GEOLOC_ALT_SPLIT_M` (metres), `GEOLOC_ALT_FALLBACK` (`high` / `low` for a missing altitude).
- High-altitude pipeline: `HIGH_ALT_WEIGHTS` (weights folder), `HIGH_ALT_WARMUP` (`auto` / `0` / `1`),
  `PPT_DEVICE=cpu` (force CPU), `HIGH_ALT_SETTINGS_JSON` (CPU equivalence tests only; logged as a warning).
- Low-altitude pipeline: folders as above (`<models>/low_alt`, `<preprocess>/low_alt`), `GEOLOC_WARMUP=0` (skip its warm-up).

## Build
1. `sha256sum uav-geoloc-base_jp6-arm64.tar.gz` must equal `81efc39a80360761b8df4de842352a63953ba75ed164a1584afa8bef1086117f`; then `docker load -i uav-geoloc-base_jp6-arm64.tar.gz`.
2. `docker build -t team5624-jetson:7.0.0 -t team5624-jetson:dev .` (BuildKit, ~4 GB free disk). Tag the image with
   the high_alt version it was tested with.

If the build fails at `apt-get update` with `Temporary failure resolving`, Docker's DNS servers are blocked on that
network (seen on a laptop whose `/etc/docker/daemon.json` lists 9.9.9.9 / 1.1.1.1 / 8.8.8.8): add the router's DNS to
that list and restart Docker, or build on another network.

## Test on the Jetson (to do next)
Run on a real Orin at 15 W (`sudo nvpmodel -m 2`), with the harness from the team kit (updated kit published 4 Dec):

    python3 harness/evaluate.py --image team5624-jetson:7.0.0 --code code --models models \
        --map <map> --dataset <dev set>

Check first: per-frame time against the 30 s limit (stderr logs the time breakdown per frame), GPU memory, the
warm-up, and the answers against `code_v7_fast` on the dev set. The open risks are listed at the end of
`code/high_alt/CHANGELOG.md`. Unit tests in the image: `tests/high_alt/README.md`.

## Freeze and submit (updated `tools/freeze.py`)
    python3 tools/freeze.py <this folder> --image team5624-jetson:7.0.0 --team 5624 ...
Hand over `frozen/` (plus the GPU-server image from `../container_gpu`). We do not hand over `preprocess/`; ideaForge runs `code/preprocess`.

## To do
- Measure on the Jetson (above); set the real altitude split.
- DEM tiles into `models/dem/`.
- Low-altitude pipeline: weights into `models/low_alt/`, packages into the image, then the same Jetson checks (time per
  frame, GPU memory with both pipelines loaded, start-up time) and its answers vs p1_pipeline on the dev set.
- Never use other test images or ordering (SPEC section 6).

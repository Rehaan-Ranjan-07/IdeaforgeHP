# container_jetson

Jetson Orin NX 16 GB (15 W) submission, following the end-term team kit (`interface/SPEC.md` v3, published 4 Dec):
`run serve` protocol, `code/preprocess`, 10 min start-up, two images (this one and `../container_gpu`) with the same setup.

**This folder is the single source of the pipeline.** `code/` and `models/` here run unchanged on the GPU server;
`../container_gpu/scripts/sync_code.sh` copies them there (`--check` verifies the copy and the shared pins). The code has no
Jetson-only paths (it uses `cuda` when
available), so there is no `x86/` package and no `PLATFORM_DIFFERENCES.md`. Do not add a platform-specific change that
improves accuracy on only one platform: ideaForge compares the two runs and penalises it. The platform differences
(base image, CUDA, torch wheel, `--runtime nvidia` vs `--gpus all`) are tabled in `../container_gpu/README.md`.

Platform: JetPack 6.x / L4T R36.4, Ubuntu 22.04, Python 3.10, CUDA 12.6, cuDNN 9.3, TensorRT 10.3 (JetPack 6.0 and 7 not compatible).

## Code status
- `code/run` (run 1.3.0, caps GDAL's block cache at 512 MB): serve protocol; every metadata row goes through `code/altitude_router.py` (1.0.0):
  `alt >= GEOLOC_ALT_SPLIT_M` (default **750 m** since low_alt 2.1.x; it was 500 m, the lowest altitude the high pipeline supports on the Jetson) -> high-altitude pipeline, else low-altitude pipeline.
- High-altitude pipeline: `code/high_alt/` **10.1.0** = `code_v7_fast` ported to the Jetson stack (same settings as its
  `run_tile.sh`; 7.1.0 torch-free MaDCoW; 7.2.0 adds precomputed coarse map features (-0.9 s per frame on the Orin Nano; off by default since 9.1.0, and `code/preprocess` does not build them); 8.0.0 = code_v9_prepalt preprocessing order for frames >= 500 m, see its CHANGELOG entry; 8.1.0 = final_highalt v2 confidence score (off by default, `HIGH_ALT_CONF=1`; `code/high_alt/CONFIDENCE.md`); 9.0.0 = CLAHE before Wallis; 9.1.0 = map cache x2..x16; 10.0.0 = Wallis inside the MaDCoW step and CLAHE last, on by default at every altitude, as low_alt 3.0.0 (`HIGH_ALT_CONTRAST=wallis` = Wallis only; answers change, see its CHANGELOG entry); 10.1.0 = map files with the same name in different sub-folders (one folder per scene, each with `BAND.tif`) get their own preprocessing artefacts (no answer change for a flat map folder); **11.0.0** = fixed image preprocessing order MaDCoW + Wallis -> Restormer -> DEM for every frame (no 500 m switch) and no CLAHE (`HIGH_ALT_CONTRAST` removed; answers change)). Versions, module moves, every change and its check: `code/high_alt/CHANGELOG.md`.
- Low-altitude pipeline: `code/low_alt/` **4.0.0** = F'' (fixed image preprocessing order Restormer -> MaDCoW + Wallis -> DEM at every altitude, no CLAHE: retrieval tile = ortho, match tile = Wallis ortho (4.0.0); B's worker starts on the first low-altitude frame, never for high-altitude frames, and that frame waits for it within its time budget (3.4.0; `GEOLOC_B_START=eager` = start before READY, 3.3.0), finalised preprocessing with the torch-free MaDCoW (3.0.0), per-frame 5 km circle reads of the tile banks (2.5.0), SAMF-D1, X3-valid answer rule, X4 BIC, B's back-end in a worker process, E0, a-contrario confidence (off by default, `GEOLOC_LOW_CONF=1`); `GEOLOC_LOW_MODE=legacy` restores 1.x; B's tile indexes built by `preprocess` and checked at serve start (2.4.0); `code/low_alt/CHANGELOG.md`). Base: **1.2.0** (1.1.0 torch-free MaDCoW; 1.2.0 precomputed map ladder for the CFOG rerank, off until checked) = p1_pipeline (`P1` @ 4f7a57d, `geoloc/`) ported unchanged in
  method and constants (Python 3.11 -> 3.10; imports and paths only), via `code/pipeline_low.py` (1.1.0). Changes, what was
  dropped, checks and open risks: `code/low_alt/CHANGELOG.md`. Needs its weights in `models/low_alt/` (not committed; list, sizes and SHA-256 in `models/README.md`) and its
  packages (timm, peft, ...), which `requirements.txt` pins; without the weights it logs the error and its frames answer `no_match`.
- Run on the company Orin NX 16 GB (both pipelines + B, Pokhran frames: `run_results/pokhran_2026-12-06/`, at high_alt 8.0.0 /
  low_alt 2.1.1) and on an Orin Nano (high_alt); the versions above have not all been re-run on a Jetson.

## Layout (the team folder of the kit)
- `Dockerfile`, `requirements.txt`, `gpu_check.py`: the team image = environment only, built `FROM uav-geoloc-base:jp6-arm64`
  (pinned torch 2.8.0 / torchvision 0.23.0 Jetson wheels, numpy 1.26.4, OpenCV 4.10; `requirements.txt` pins scipy
  1.15.3, rasterio 1.4.4, pyproj 3.7.1 and their dependencies; offline env).
- `code/` (mounted at `/data/code`):
  - `run`: entry point (`/data/code/run serve`). Prints `READY`, then one `RESULT,...` line per metadata row, 30 s each.
  - `preprocess` (7.2.0): no arguments; reads `/data/map`, writes `/data/preprocess/high_alt/` (map base copies, hashed map
    cache (uncompressed), `manifest.json` with format and component versions; precomputed coarse features `coarse_feat/` only with
    `build_coarse=True`, which `code/preprocess` does not pass), then `/data/preprocess/low_alt/` (pyramid, SAMF and Config A
    tile banks, whitening, map ladder `ladder/`, B's tile indexes `B/idx_d1`, `B/idx_cfga` (low_alt 2.4.0), `map_manifest.json`; needs CUDA), `index.json` (each pipeline's folder, manifest,
    status, seconds) and `preprocess.log`. The precomputed features / ladder are optional (a failure is a WARNING) and memory-mapped at serve. One failing pipeline does not stop the
    other; exit 1 if either failed. ideaForge runs it once on the GPU server (x86_64, Blackwell, offline, with the
    `container_gpu` image); both images load its output, so it must write platform-independent formats and no TensorRT
    engines. Everything it reads (weights, DEM) must be in `models/`.
  - `altitude_router.py`, `pipeline_high.py` (adapter -> `high_alt/runner/serve.py`), `pipeline_low.py` (adapter ->
    `low_alt/locate.py`).
  - `high_alt/`: `common/` (device, scoring, speed flags), `map_prep/` (map preprocessing + map/DEM readers),
    `image_proc/` (frame preprocessing, camera model, flattening), `runner/` (localisation + serve adapter).
  - `low_alt/`: the source package's modules (`locate.py` = per-frame Localizer, `prep_v2.py`, `cfog.py`, embedders,
    `matchers/minima_eloftr.py`, ...), `constants.json`, `rule/`, `mapprep/` (preprocess steps), `third_party/` (vendored,
    verbatim), `docs/` (the source's declarations, platform notes, licences).
- `models/` (mounted at `/data/models`; only `high_alt/weights/` is committed):
  - `high_alt/weights/`: `camera_maps.npz`, `restormer_thermal_merged.pth` (the `code_v7_fast` Restormer with GDFN hidden neurons pruned; widths stored in the file; SHA-256 `3ae8c1d16c9a1230700fd13d46db67c8cc927b1fb8be06cffaaca74233d15f0d`; the unpruned original is `9ce6941ddf3208d21709c07dc0ab65a3c25d61044828df061e8af4256c2894dd`).
  - `low_alt/`: `samf_d1/`, `configA/`, `torch/` (DINOv2 hub checkout + checkpoint), `thermal/`, `minima/` (`samf/` only for
    `GEOLOC_LOW_MODE=legacy`); not committed, list with sizes and SHA-256 in `models/README.md`.
  - `dem/` (shared by both pipelines): Copernicus GLO-30 tiles of the map region (the end-to-end copy has the Pokhran tiles N26/N27 E071;
    the released map needs its own; without them the pipelines run without the DEM gate and log a warning). Declare in the report. `tools/map_preprocessing/preprocess_map.py --map <map.tif> --no-cache`
    works out the tiles from the map's coordinates and downloads them here (host-side, needs the internet; see its README).
- `tests/high_alt/`: v7's tests ported to the new layout, plus tests for the port (not frozen). See its README.

`code/` and `models/` are mounted at run time, not baked into the image; `tools/freeze.py` packs them with the image into `frozen/`.

## Settings for local tests (defaults are the evaluation's)
- Folders: `GEOLOC_MAP_DIR`, `GEOLOC_PREPROCESS_DIR`, `GEOLOC_MODELS_DIR`, `GEOLOC_IMAGES_DIR`, `GEOLOC_SCRATCH_DIR`,
  `GEOLOC_PREPROCESS_LOG`.
- Router: `GEOLOC_ALT_SPLIT_M` (metres), `GEOLOC_ALT_FALLBACK` (`high` / `low` for a missing altitude).
- High-altitude pipeline: `HIGH_ALT_WEIGHTS` (weights folder), `HIGH_ALT_WARMUP` (`auto` / `0` / `1`),
  `PPT_DEVICE=cpu` (force CPU), `HIGH_ALT_SETTINGS_JSON` (CPU equivalence tests only; logged as a warning; `'{"coarse_precomputed": true}'`
  switches the precomputed coarse features on; they are off by default since high_alt 9.1.0).
- Low-altitude pipeline: folders as above (`<models>/low_alt`, `<preprocess>/low_alt`), `GEOLOC_WARMUP=0` (skip its warm-up),
  `GEOLOC_LOW_LADDER` (`off` / `grey` / `cfog`: the CFOG rerank's map ladder; default from `low_alt/speed.json`, `off`).
- `GDAL_CACHEMAX` (MB, default 512 set by `code/run`).

## Build
1. `sha256sum uav-geoloc-base_jp6-arm64.tar.gz` must equal `81efc39a80360761b8df4de842352a63953ba75ed164a1584afa8bef1086117f`; then `docker load -i uav-geoloc-base_jp6-arm64.tar.gz`.
2. `docker build -t team5624-jetson:<tag> .` (BuildKit, ~4 GB free disk). The image holds only the environment
   (Dockerfile and `requirements.txt` unchanged since the 7.0.0 build of 4 Dec); give the GPU image the same `<tag>`
   (`team5624-gpu:<tag>`), so the frozen pair is easy to tell apart.
3. `python3 <kit>/tools/freeze.py --check-base team5624-jetson:<tag>` must print `BASE OK`. It needs the whole kit,
   `base/published.json` included: without it `harness/evaluate.py` warns "no published base for linux/arm64 images;
   tools/freeze.py will refuse ..." and the freeze fails. An image built FROM a base built on the board (instead of the
   organisers' tar) fails this check.

If the build fails at `apt-get update` with `Temporary failure resolving`, Docker's DNS servers are blocked on that
network (seen on a host whose `/etc/docker/daemon.json` lists 9.9.9.9 / 1.1.1.1 / 8.8.8.8): add the router's DNS to
that list and restart Docker, or build on another network.

## Test on the Jetson
Run on a real Orin at 15 W (`sudo nvpmodel -m 2` on the Orin NX; the harness stops at any other mode unless given
`--any-power-mode`, needed on a board without sudo or on an Orin Nano, whose 15 W is mode 0), with the end-term kit's harness:

    python3 harness/evaluate.py --image team5624-jetson:<tag> --code code --models models --preprocess <pre> \
        --map <map> --dataset <dev set>

Check first: per-frame time against the 30 s limit (stderr logs the time breakdown per frame), GPU memory, the
warm-up, and the answers against `code_v7_fast` on the dev set. The open risks are listed at the end of
`code/high_alt/CHANGELOG.md`. Unit tests in the image: `tests/high_alt/README.md`.

## TensorRT
None is used now. If it is added: build the engines in the `serve` start-up under `/tmp` (an engine only loads on the GPU and
TensorRT version that built it; start-up limit 10 min on both platforms). For the Jetson only, prebuilt engines may be
shipped in `models/` (built on an Orin NX, L4T R36.4, TensorRT 10.3), at own risk: keep the build-at-start-up fallback.
Never put engines in `preprocess/`.

## Freeze and submit (`tools/freeze.py` from the end-term kit)
What must be inside, with the rule behind each item: `SUBMISSION_CHECKLIST.md`. The whole sequence on the Jetson (base,
build, image check, staging, freeze, test of the frozen files): `tools/build_and_freeze_jetson.sh`.
Stage the team folder with `tools/stage_submission.py --models <models> --out <team folder> --link` (copies `code/` without
`__pycache__/` and test outputs, verifies every model file and its SHA-256; `--check-only` verifies a models folder alone).
Then from the kit root:

    python3 tools/freeze.py <team folder> --image team5624-jetson:<tag> --image-x86 team5624-gpu:<tag> --team 5624 \
        --public-datasets "Copernicus DEM GLO-30; ..."

`frozen/` = `solution.tar` (code + models), `image.tar` (this image, without the base layers), `image_x86.tar`,
`freeze.json`. We do not hand over `preprocess/`. First submission 6 Dec (not scored: `frozen/` + `report/`), final
12 Dec 18:00 (`frozen/`, `README.md`, `report/`, `presentation/`); make a new freeze for each (move the old `frozen/`
aside first). Test the frozen files: on x86 + GPU `evaluate.py --submission <team folder> --run-preprocess --preprocess pre/
--map <map> --dataset <dev set>`, then on the Jetson with the same `pre/` and without `--run-preprocess`.
After 6 Dec keep the overall approach; list every later change in the report.

## To do
- Measure on the Jetson (above); altitude split is set to 750 m (low_alt F'' below, high_alt from 750 m; was 500 m); re-check after Jetson measurements. Image preprocessing order is fixed per pipeline, not switched on altitude (6 Dec): low_alt Restormer -> MaDCoW -> DEM, high_alt MaDCoW -> Restormer -> DEM.
- After the map release: put the DEM tiles of the released region in `models/dem/` (the preprocessing runs offline on the
  GPU server, so they must be in `models/` before the final freeze).
- Re-test `../container_gpu` (steps in its README) with the current code on an x86 + GPU machine (Blackwell if available);
  run `preprocess` there and serve on both platforms with the same output (last x86 run: low_alt 2.1.1, 6 Dec).

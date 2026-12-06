# Jetson submission checklist (team 5624)

What the end-term evaluation expects inside the Jetson submission, and the rule behind each item. Written against
origin/main `72e0209` (high_alt 10.1.0, low_alt 3.4.0) and the end-term team kit (`EXPORTED_FROM bf4dc0c`).

Sources, cited as:
- **SPEC** = kit `interface/SPEC.md` v3, by section. The SPEC wins over the tools and over the guidelines wherever they disagree (SPEC preamble).
- **GL** = `ideaForge End-Term Submission Guidelines.pdf`, by page.
- **freeze.py:N**, **evaluate.py:N** = kit `tools/freeze.py` and `harness/evaluate.py`, by line.
- **platform.md** = kit `docs/platform.md`.

Tools in this folder: `tools/stage_submission.py` (stages and verifies the team folder) and
`tools/build_and_freeze_jetson.sh` (the command sequence to run on the Jetson).

---

## 1. The image (`team5624-jetson:<tag>`, linux/arm64)

| # | Item | Rule | Status at 2cfd6fe |
|---|---|---|---|
| I1 | `FROM uav-geoloc-base:jp6-arm64`, loaded from the organisers' tar `uav-geoloc-base_jp6-arm64.tar.gz` (sha256 `81efc39a80360761b8df4de842352a63953ba75ed164a1584afa8bef1086117f`, kept in `uav-geoloc-base_jp6-arm64.tar.gz.sha256`). Never build the base yourself. | SPEC 1 "Your team images"; kit README "Get started" 3; freeze.py:452-458 | Dockerfile `ARG BASE_IMAGE=uav-geoloc-base:jp6-arm64` OK |
| I2 | The base is identified by its layers, not by tag or ID: the first 24 layers must have chain ID `sha256:9e762e22b018abc8541ed2e26e91efc19c584881a49566173be416a4ab080ae9` (`base/published.json`; config digest `dbf4b41b2484...`). Check with `python3 <kit>/tools/freeze.py --check-base team5624-jetson:<tag>` (prints `BASE OK`). | freeze.py:118-149, 442-459 | The Orin Nano's base has ID `dbf4b41b2484` = the published config digest (board_system_facts, 5 Dec). A base built on a board from `base_kit/` (container_jetson/bench, not on main) has other layers: freeze.py refuses every image built FROM it. |
| I3 | Architecture `linux/arm64` (`docker image inspect -f '{{.Os}}/{{.Architecture}}'`). | freeze.py:449-451 | built on the Jetson, so arm64 |
| I4 | Layers saved gzip or uncompressed, not zstd (freeze.py measures each layer and stops on zstd, after it has already created `frozen/`). Use Docker's default compression. | freeze.py:186-190 | default build, OK |
| I5 | What the Dockerfile adds (environment only): apt `libopenblas0 libgomp1 libjpeg-turbo8 libpng16-16`; cuSPARSELt 0.7.1.0 (sha256-checked) into `/usr/local/cuda/lib64`; torch 2.8.0 + torchvision 0.23.0 Jetson cu126 wheels (sha256 in the URL), numpy 1.26.4; `/opt/env/constraints.txt` + `ENV PIP_CONSTRAINT` so no later install replaces the GPU torch; `opencv-contrib-python-headless==4.10.0.84`; `requirements.txt`; `/opt/env/gpu_check.py`. Same pins as kit `base/versions.env` and `starter/Dockerfile`. | platform.md "Things to know"; evaluate.py:483-491 (CPU-only torch warning) | OK |
| I6 | Python packages pinned in `requirements.txt` (exact versions, aarch64 wheels): scipy 1.15.3, rasterio 1.4.4, pyproj 3.7.1 (high_alt + DEM); timm 1.0.11, peft 0.14.0, transformers 5.20.2, accelerate 1.15.0, einops 0.8.2, kornia 0.6.11, loguru 0.8.0, yacs 0.1.8, joblib 1.6.0, pytorch-lightning 2.6.6, tqdm 4.67.1 (low_alt) and their transitive pins. Deliberately absent: pandas, faiss, googledrivedownloader, h5py, matplotlib, xformers (stubbed or training-only; B's worker gets stubs via `b_index.py:63`). | GL p5 "self-contained"; SPEC 2 (no network: nothing can be installed at run time) | Every serve-time import resolved in the 7.0.0 image on the company Orin NX (run_results/pokhran_2026-12-06, low_alt + high_alt + B). Dockerfile and requirements.txt unchanged since 4 Dec (`4ddd7bf`), so the 7.0.0 image is the current environment. |
| I7 | `ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/data/models/hf TORCH_HOME=/data/models/torch` (as the starter image). low_alt overrides `TORCH_HOME` to `/data/models/low_alt/torch` in-process (`low_alt/locate.py:150`, `preprocess.py:56`, `b_index.py:63`). `/data/models/hf` does not exist and nothing reads it. | SPEC 2 "No network"; kit starter/Dockerfile | OK |
| I8 | Baked in vs mounted: nothing of `code/` or `models/` is baked in. The harness mounts `code/` at `/data/code:ro` and `models/` at `/data/models:ro`; the image is environment only, and ENTRYPOINT/CMD are ignored. | SPEC 1 "Your team images", SPEC 2; evaluate.py:502 | OK. **Open question**: GL p1 (1.1) describes "one Docker image ... with all models, code and scripts inside it" and "a single entry point taking the preprocessed reference folder, the input folder and an output path"; the SPEC (which the tools implement) mounts code/models and uses the stdin `run serve` protocol. Follow the SPEC; confirm with ideaForge if in doubt. Baking code/models in as well would count them twice in storage. |
| I9 | Tag convention: `team5624-jetson:<tag>` and `team5624-gpu:<tag>` with the same `<tag>` for the pair frozen together. freeze.json records the tag and the digest of each image. A rebuild changes the digest: keep the images that were frozen. | SPEC 5 "Back up frozen/" | README used `team5624-jetson:7.0.0` (named after the high_alt version of the time); the image holds no code, so the tag names the environment. |
| I10 | Size and layer rules: freeze.py applies **no size limit** and no layer-count limit. It strips the 24 base layers from `image.tar` and records `storage_bytes.image_above_base` = uncompressed size of the layers above the base. Storage is the second tie-breaker (GL p5): image above base + `code/` + `models/` + the organisers' preprocess output; the GPU image does not count. | freeze.py:548-575; SPEC 5 "Storage"; GL p5 | 7.0.0 image 5.53 GB vs base 4.07 GB on the Nano (`docker images`): about 1.5 GB above the base |
| I11 | Image checks on the device before the freeze: `gpu_check.py` (cuDNN, cuBLAS, CUDA kernels) and every serve-time import, with the evaluation's flags. | kit README; evaluate.py:483-491 | `tools/build_and_freeze_jetson.sh` step 3 |

## 2. `code/` (frozen in `solution.tar`, mounted read-only at `/data/code`)

| # | Item | Rule | Status |
|---|---|---|---|
| C1 | `code/run`: executable file, `#!/usr/bin/env python3`, answers `run serve` (READY, header, one `RESULT` line per row, flushed). | SPEC 1, SPEC 3; freeze.py:87, 470-473 (refuses a non-executable `run`) | git mode 100755 OK |
| C2 | `code/preprocess`: executable, no arguments, writes `/data/preprocess/preprocess.log`; it runs on the GPU server in the GPU image, offline. | SPEC 4 "Convention"; freeze.py:87, 509-511 | git mode 100755 OK |
| C3 | Both pipelines and their adapters: `altitude_router.py` (split 750 m), `pipeline_high.py` -> `high_alt/` (`common/`, `image_proc/`, `map_prep/`, `runner/`), `pipeline_low.py` -> `low_alt/` (`locate.py`, `prep_v2.py`, `cfog.py`, embedders, `matchers/minima_eloftr.py`, `mapprep/`, `b_index.py`, `b_client.py`, ...). | SPEC 1 ("code/ holds your solution") | present (stage_submission.py checks 34 key paths) |
| C4 | Vendored `low_alt/third_party/`: `final_prep/`, `newprep/` (incl. `thermal/camera_maps.npz`, sha256 `ebedd7fc...`), `samf/`, `samf_d1/` (incl. `dinov2-base/config.json`), `b_backend/` (B's worker, stubs, `samf_cfog/`), `uav_pipeline/`. `VENDORED.md` lists sources and licences. | GL p2 (1.3 "include every model, weight and dependency"); GL p5 | present |
| C5 | JSON configs: `low_alt/constants.json`, `low_alt/f2.json`, `low_alt/speed.json`, `low_alt/rule/frozen_R2na_x3.json`, `low_alt/third_party/samf_d1/dinov2-base/config.json`. high_alt keeps its settings in code (`runner/serve.py`). | — | present, parse |
| C6 | Must NOT be in it: `__pycache__/`, `*.pyc`, `.git/`, `.pytest_cache/`, `.ipynb_checkpoints/`, test outputs, run logs, dev scripts, large data, TensorRT engines. freeze.py packs everything in `code/` and only warns about the common strays. | SPEC 5 "Before the submission deadline" 1; freeze.py:92, 474-479 | the repo tree is clean (`.gitignore` covers `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `*.engine/*.plan/*.trt/*.onnx`), but a working tree that ran tests has `__pycache__/`: `stage_submission.py` leaves all of these out. `tests/`, `tools/`, `run_results/` are outside `code/` and are not frozen. |
| C7 | No `x86/` folder and no `PLATFORM_DIFFERENCES.md` at the team root: both platforms use the same `code/` and `models/` (platform switch inside the code: `cuda` when available). | SPEC 1 "Same setup on both platforms"; freeze.py:485-492 | none (by design, README) |

## 3. `models/` (frozen in `solution.tar`, mounted read-only at `/data/models`)

Sizes and SHA-256 from the copy used for the Pokhran end-to-end runs (`pokhran_e2e/models` on the team's SSD, hashed 6 Dec).
"pinned" = the hash is written in the code or the docs and must match; "reference" = the hash of that copy (a retrained model
legitimately differs). `stage_submission.py` holds the same table.

| Path under `models/` | Bytes | SHA-256 | Loaded by | Need |
|---|---|---|---|---|
| `high_alt/weights/camera_maps.npz` | 597,143 | `ebedd7fc7167aeab553b56c58e48f3a7be713fcf67db3e8f32a25696983cc00f` (pinned: same bytes as the vendored copy, `prep_v2.py:325`) | `high_alt/image_proc/__init__.py:113` via `runner/serve.py:365` | **required** (serve). Committed in the repo. |
| `high_alt/weights/restormer_thermal_merged.pth` | 92,293,343 | `3ae8c1d16c9a1230700fd13d46db67c8cc927b1fb8be06cffaaca74233d15f0d` (pinned, README: neuron-pruned) | `high_alt/image_proc/__init__.py:113` via `runner/serve.py:365` | **required** (serve). Committed in the repo. |
| `low_alt/thermal/restormer_thermal_merged.pth` | 92,293,343 | `3ae8c1d1...5f0d` (pinned) | `low_alt/locate.py:149` -> `prep_v2.py:320-333` (D); `b_index.py:56` (B, serve and preprocess) | **required**. Byte-identical to the high_alt copy. |
| `low_alt/samf_d1/D1bestmodel.pth` | 598,910,745 | `b761b3b556a9a6bc86d6009978050096171abd906eeb4f56275b8f3e45988299` (reference) | `low_alt/samf_embed.py:151` (D, `f2.json` `samf: d1`; serve and `mapprep/q02_tiles.py`); `b_index.py:51` (B) | **required** (serve, preprocess) |
| `low_alt/configA/ckpt_best.pth` | 9,360,338 | `8020d54fa82ba09d3fa084ddabe4c85d8082f09c3acca5800ab39526bb995a14` (reference) | `low_alt/locate.py:151` + `configa_dinov2_embed.py`; `preprocess.py:56`; `b_index.py:55` | **required** (serve, preprocess) |
| `low_alt/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth` | 346,378,731 | `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73` (reference) | DINOv2 `hubconf.py` (pretrained) under `TORCH_HOME=<models>/low_alt/torch`: `locate.py:150`, `preprocess.py:56`, `b_index.py:63` | **required** (serve, preprocess): the base of Config A |
| `low_alt/torch/hub/facebookresearch_dinov2_main/` (202 files, 2.9 MB) | — | code checkout, not pinned | `configa_dinov2_embed.py:41-44`, `b_backend/samf_cfog/pipeline/embedders.py:139-142`: `torch.hub.load(<dir>, "dinov2_vitb14", source="local")`. `hubconf.py` imports every `dinov2.hub` submodule (cell_dino, xray_dino, dinotxt): keep `dinov2/` whole | **required** at 2cfd6fe. Not needed once the code vendors `low_alt/third_party/dinov2_hub/` (uncommitted low_alt 2.4.2 work in the main working tree); stage_submission.py follows whichever code it stages. |
| `low_alt/minima/repos/EfficientLoFTR/` (91 files, 7.5 MB) | — | checkout of zju3dv/EfficientLoFTR at `ffd4a46` (last Apache-2.0 commit), not pinned | `low_alt/matchers/minima_eloftr.py:16,25-26`: `from src.loftr import LoFTR, full_default_cfg, reparameter` | **required** (serve, X3) |
| `low_alt/minima/weights/minima/minima_eloftr.ckpt` | 64,369,865 | `535dabbe4f8c89640526bcf0253b9ccf0941d268f0c9afc1084aa3dd8a26dc64` (reference) | `low_alt/matchers/minima_eloftr.py:17,31` | **required** (serve) |
| `low_alt/samf/samf_best_model.pth` | 355,953,728 | `61c7d1c3e0be47f76a9c64579212e478ab6d703cbfe4d34099048eb6948229b7` (pinned prefix `61c7d1c3e0be47f7`, `third_party/VENDORED.md:40`) | `low_alt/samf_embed.py:108` (paper SAMF) only with `GEOLOC_LOW_MODE=legacy`; in the default F'' mode D1 replaces it (`samf_embed.py:146-157`) | **optional (legacy only)**: 356 MB of storage if shipped |
| `low_alt/samf/tad_x2_epoch13.pth` | — | — | `low_alt/uav_query.py:76` only with `GEOLOC_TAD` on (`f2.json`, `constants.json` set it off) | optional; not in the SSD copy |
| `dem/Copernicus_DSM_COG_10_N26_00_E071_00_DEM.tif` | 40,802,381 | `2c0ffe755cee7131e262c7f031b6acf913ac6489a1e3fcb2a12149477c09bf46` | `high_alt/runner/serve.py:239-246` (`find_dem`), `low_alt/config.py:29` + `locate.py:157-161` | optional (both pipelines run without the DEM gate and log a warning); **Pokhran tiles: replace with the tiles of the released map** |
| `dem/Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif` | 43,636,362 | `749396b83f4315cadad1a9bd0e383883e9fb626ab1038a1475ee56f0ec78e388` | as above | as above |

Total of the SSD copy: 1.65 GB (code/ 3.0 MB), 1.30 GB without `samf_best_model.pth`.

Cross-check of `models/README.md` against the code (fixed in the same commit as this file):
- Missing from it: the two `high_alt/weights/` files (committed in the repo, but frozen from `models/` like the rest).
- Wrong need: `low_alt/samf/samf_best_model.pth` was "yes (serve and preprocess)"; the default F'' mode never loads it (its own D1 row said so).
- Wrong statement: "`tools/freeze.py` freezes it with `code/` and `preprocess/`": under SPEC v3 `preprocess/` is not frozen (SPEC 4, freeze.py:26, 493-495).
- Stale: "The weights are not in this folder yet", "low_alt 2.0.0". No path mismatches: every listed path is the path the code joins.
- Listed but never loaded by the default settings: `samf_best_model.pth` (legacy), `tad_x2_epoch13.pth` (TAD off).
- Duplicate: the two Restormer copies are byte-identical (`3ae8c1d1...`). The code reads both paths (`serve.py:365`, `locate.py:149`, `b_index.py:56`); a symlink does not save space, because freeze.py stores symlinks as files (freeze.py:463 `dereference=True`). Sharing one copy (-92 MB of storage) needs a code change.
- Negligible: the checkouts carry unused `assets/`, `notebooks/`, `docs/` (about 9 MB in total).

## 4. Not handed over

| Item | Rule |
|---|---|
| `preprocess/`: the organisers run `code/preprocess` once on the GPU server; both images load that output. freeze.py warns if the team folder has one; `stage_submission.py` refuses. | SPEC 4 "We run your preprocessing"; freeze.py:493-495; GL p2 (1.3) |
| TensorRT engines: none are used. If added: build at serve start-up under `/tmp` (Jetson prebuilt engines in `models/` allowed at own risk, with a build fallback); never in `preprocess/`. | SPEC 3 step 1, SPEC 4 "Rules for the output" |
| Anything downloaded at run time: nothing may be. All weights, checkouts and the DEM are in `models/` before the freeze. | SPEC 2 "No network", SPEC 4; GL p5 "Not allowed" |
| Working `code/`, `models/`, `preprocess/` folders: only `frozen/` counts. | SPEC 5 step 5 |

## 5. Runtime constraints the code must meet

| Constraint | Rule | Where the code meets it / risk |
|---|---|---|
| `--network none --read-only --tmpfs /tmp:size=8g,exec -e HOME=/tmp --shm-size=2g --runtime nvidia` | SPEC 2; evaluate.py:59-60, 77-80 | low_alt/high_alt write only under `/tmp` (`config.SCRATCH`, high_alt `SCRATCH_DIR`, `prep_v2.py:327` mkdtemp); DINOv2 is loaded with `source="local"` (no trusted_list write, no GitHub query). `/tmp` is RAM and counts against the 16 GB. |
| `/data/*` read-only during serve; `/data/preprocess` writable only during preprocess; dataset folder holds only the current image | SPEC 1 table, SPEC 3 step 3 | serve never builds map artefacts (run 1.4.0); `code/run` stops before READY if neither pipeline loads |
| Start-up to READY <= 10 min (not timed); page cache dropped before serve | SPEC 3 step 1, SPEC 2; evaluate.py:355 | NX p7 run: high 68 s + low 121 s (B worker 41 s) at older versions (high_alt 8.0.0, low_alt 2.1.1) |
| 30 s per frame (late = no_match; > 60 s or crash = restart; 3 failures in a row end the run) | SPEC 3 step 5; evaluate.py:351-354 | high_alt checks its 30 s limit between stages, so a frame can end later (`runner/serve.py:92`); NX estimate ~2 % of frames > 30 s in the degraded GPU state (Nano bench notes) |
| Power: nvpmodel mode 2 (15 W, Orin NX); evaluate.py stops otherwise unless `--any-power-mode`; jetson_clocks is not used by the evaluation | platform.md; evaluate.py:103, 380-391 | the Orin Nano's 15 W is mode 0 and the company NX has no sudo: their runs need `--any-power-mode` |
| Memory: Orin NX 16 GB shared CPU/GPU, about 13 GB available | SPEC 2 "Memory"; low_alt CHANGELOG 3.4.0 | NX p7: peak used 14.7 of 15.7 GB, lowest available 920 MB (serve 4.8 GB + B worker 1.9 GB peak). 3.4.0 starts B during the first low frame: "expected to fit, not yet run there". |
| Each image answered on its own | SPEC 6 | see "Risks" below (B's lazy start, time budgets) |

## 6. The x86 twin (`team5624-gpu:<tag>`, linux/amd64)

- Required: a freeze without `--image-x86` stops (freeze.py:501-503); it must be built `FROM uav-geoloc-base:x86-twin`
  (`base/published_x86.json`: 15 layers, chain ID `sha256:b9971b24...`, tar sha256 `ae1ef670...`) and is checked like I2.
- It runs `serve` on the GPU server (accuracy only) and `code/preprocess` (SPEC 1, SPEC 4), so it must import everything both
  pipelines and `code/preprocess` import, with torch 2.8.0 cu128 (sm_120 for Blackwell), numpy 1.26.4, OpenCV 4.10.0.84 and the
  same `requirements.txt` versions.
- Same code: without `x86/`, both platforms run the one `solution.tar` (evaluate.py `--submission`), so the code cannot drift;
  only the environment can. Same models, thresholds and decision logic (SPEC 1, GL p2 1.2).
- `container_gpu/` holds the x86 Dockerfile (FROM the twin, torch / torchvision by the kit's cu128 wheel URL + sha256), README,
  `gpu_check.py`, the same `requirements.txt` and a synced `code/`: `scripts/sync_code.sh --check` must print `sync OK`
  before `team5624-gpu:<tag>` is built. GL p3 also expects `preprocessing/` (still empty) in the hand-over.
- Build it on an x86_64 machine (native; the Jetson cannot build or run amd64 without emulation). freeze.py must see both images in
  one Docker image store: load the x86 image's `docker save` tar on the Jetson, or move this Jetson image to the x86 machine and
  freeze there (freeze only saves images, it runs none). The Jetson image is the smaller transfer.

## 7. The freeze and the hand-over

`python3 <kit>/tools/freeze.py <team> --image team5624-jetson:<tag> --image-x86 team5624-gpu:<tag> --team 5624 --public-datasets "<as in the report>"`
(SPEC 5 step 2). `<team>` = the folder from `tools/stage_submission.py` (`code/`, `models/`, nothing else that matters).

`frozen/` after the freeze (SPEC 5; freeze.py:9-20):
- `solution.tar` (code/ + models/, symlinks stored as files, exec bits of `run`/`preprocess` forced on: freeze.py:430-435)
- `image.tar` (Jetson image without the 24 base layers), `image_x86.tar` (GPU image without the 15 twin layers)
- `freeze.json` (spec 3, team, public datasets, sha256 of solution.tar, image digests and tags, storage, upload bytes)
- no `solution_x86.tar` / `PLATFORM_DIFFERENCES.md` (no `x86/`), no `preprocess_image.tar` (the GPU image runs preprocess)

Rules around it: freeze.py refuses an existing `frozen/` (freeze.py:519-524; move it aside, for example `frozen_6dec/`);
back up `frozen/` and never change it after handing it over; `freeze.py <team> --check` must print `FREEZE OK` (the evaluation
runs the same check and rejects a broken freeze); test with `evaluate.py --submission` on x86 (`--run-preprocess --preprocess pre/`)
and then on the Jetson with the same `pre/` (SPEC 5 step 4). `frozen/` must be complete on every machine that runs
`--submission`, `image_x86.tar` included (freeze.verify checks every image tar, freeze.py:402-415).
`--public-datasets` must match the report: at least "Copernicus DEM GLO-30" (shipped in `models/dem/`); pretrained models
and training sets are declared in `code/low_alt/docs/DECLARATIONS.md`, several still "TO CONFIRM" (GL p5: licences must
permit non-commercial research use, declared in the final report).

| Submission | When | Hand over | Rule |
|---|---|---|---|
| First (not scored; sets the overall approach to keep) | **6 December** | `frozen/` (both images) + `report/` | SPEC 5 "Two submissions"; kit README |
| Final (run and scored) | **12 December, 18:00** | `frozen/` (both images), `README.md`, `report/`, `presentation/` | SPEC 5; GL p3 table |

GL p3 layout for the hand-over: `container_jetson/` (Dockerfile, entry point, code, models, build/run README), `container_gpu/`
(same for x86), `preprocessing/` (single-command runner, README with expected run time and resources; SPEC 4 also wants the
expected GPU-server run time and output size in the README), `report/5624_endterm_report.pdf` (about 10 pages, GL p5: method,
data and licences, benchmarks, limitations), `presentation/5624_endterm_presentation.pdf`. The READMEs must be enough for
ideaForge to build and run everything without the team (GL p3). The map is released 24-36 h before the deadline: after that,
fetch the DEM tiles for the region (`tools/map_preprocessing/preprocess_map.py --map <map> --no-cache`), test `code/preprocess`
on it, and freeze again (SPEC 4, SPEC 5).

## 8. Risks in the code and the image (not changed here)

1. **SPEC 6, order dependence through B's lazy start.** `low_alt/f2.json` `b.start: lazy`, `wait_on_start: true`;
   `low_alt/locate.py:310-372` (`_b_client`, `_b_collect`). Whether B's reply enters a frame's answer depends on whether an earlier
   low frame already started the worker and on how long the start takes. The organisers may re-run images one container each
   (SPEC 6): every low frame is then "the first" and can get a different answer from the full run. `GEOLOC_B_START=eager`
   (3.3.0) removes the dependence at the cost of loading B for high-altitude runs.
2. **Time budgets decide answers** (low_alt `budget_s`, `x3_conf.reserve_s`, B's wait; high_alt `frame_time_limit_s`): a slower
   unit can give a different answer for the same image. SPEC 6 lists "timing" among the inputs an answer must not use; a budget
   is a grey area worth one sentence in the report.
3. **30 s is not a hard stop in high_alt** (`runner/serve.py:92`, checked between stages): a slow frame answers late (no_match,
   counted 30 s); above 60 s the container restarts (start-up again), and three in a row end the run.
4. **Memory headroom on the NX** (lowest 920 MB available in p7) with B's worker starting inside a frame (3.4.0, not run on the NX).
5. **Current versions not re-run on the target**: the NX runs used high_alt 8.0.0 / low_alt 2.1.1; main is high_alt 10.1.0 /
   low_alt 3.4.0 (answers changed on purpose in 9.x/10.0, 3.x; 10.1.0 changes no answer for a flat map folder).
6. **Storage**: the duplicate Restormer (92 MB) and the legacy `samf_best_model.pth` (356 MB) inflate the second tie-breaker.
7. **DEM is region-specific**: the shipped tiles cover Pokhran (N26-N27, E071); the evaluation map needs its own tiles in `models/dem/`
   before the final freeze, or both pipelines run without the DEM gate.
8. `code/run:64-67`: a row without a filename prints no RESULT line (harmless: the SPEC guarantees `filename` first).

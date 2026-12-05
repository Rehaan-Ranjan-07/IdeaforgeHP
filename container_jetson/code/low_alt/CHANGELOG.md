# low_alt changelog

One entry per version: what changed, whether answers changed, and how that was checked.
Versioning rules: `low_alt/__init__.py`.

## 1.3.0 (2026-12-05): SAMF-D1 retriever and E2 candidates from the 4 Dec 2026 low-altitude bundle (both opt-in)

Answers with the shipped settings: **unchanged** (`speed.json`: `retriever` "samf", `e2.extra` 0; every new knob is off, nothing
else in the pipeline moved). `constants.json` and `rule/` are untouched. Source: the Drive bundle "P1 pipeline D + experiment 2 (E2)"
(4 Dec 2026): `d1_embedder/`, `code/eval/x3_rerank.py` (E2), `code/eval/q04_vote_cfog.py` (saved lists), `code_policy_patched/`
(call-saving knobs). The rest of that bundle's `geoloc/` is the p1_pipeline code this package already is; its `cfog.py` is older
(no optional FFT sizes) and was not ported. The research-only switches (`GEOLOC_ONLY_BELOW`, `GEOLOC_LOWALT_KSPLIT`,
`GEOLOC_X3_LOGALL` prune-study logging) were not ported.

- `retriever.py` (new): `speed.json` `retriever` ("samf" default | "d1"), env `GEOLOC_SAMF_IMPL` overrides. SAMF-D1 = the same
  8192-d interface with a DINOv2-B/14 backbone at 252 px; it REPLACES SAMF (both vendor packages are called `model`). A D1 query
  against a SAMF bank would not fail (same dimension), only be wrong, so the D1 bank is `<preprocess>/low_alt/d1/tiles`, its
  whitening prefix is `d1`, its checkpoint `<models>/low_alt/d1/D1bestmodel.pth` (`GEOLOC_D1_CKPT`); serve and preprocessing read
  the same setting (`preprocess.env_for` passes it on). `map_manifest.json` records `retriever`.
- `samf_d1_embed.py` (new, from the bundle's `d1_embedder/samf_d1_embed.py`) + `third_party/samf_d1/` (the bundle's `samf_dinov2/`
  network code, verbatim, and `dinov2-base/config.json`); `samf_embed.py` rebinds `SamfEmbedder` when the retriever is d1 (so
  serve, `mapprep/q02_tiles.py` and `uav_query` all follow). Differences from the bundle: paths from `retriever.py` (no `E:\\`),
  `torch.inference_mode()` in the forward instead of a process-wide `set_grad_enabled(False)`, `GEOLOC_DUMMY_WEIGHTS=1` smoke test.
- `e2.py` (new) + `locate.py`: E2. Below `e2.extra_max_alt_m` (250 m, metadata altitude), when none of CFOG's top 10 gives a valid
  matcher fit, also match the top `e2.extra` places of every retrieval list (round-robin by rank, a place within 0.5 tile of one
  already checked skipped); same validity test, most inliers wins (bundle: Dahisar all 500 0.738 -> 0.771, Pokaran 0.713 -> 0.715,
  frozen rule, 5 km moved starts). Knobs `es`, `extra_floor`, `cap`, `gate_psr` as in the bundle's policy patch. The trace gets
  `x3_calls` (matcher calls, extra seconds, the extra fits).
- Tests: `tests/low_alt/test_e2.py` (13, pure logic and the E2 loop with a fake matcher, no GPU), `tests/jetson/d1_smoke.py` (device).
- Checked: unit tests; on the Orin Nano see the PR description. NOT checked: SAMF-D1 and E2 on the real weights through
  `Localizer` (needs the low_alt models), and whether the bundle's tile banks fit this package's grid.

## 1.2.0 (2026-12-05): precomputed map ladder for the CFOG rerank (opt-in), uncompressed pyramid, first-frame loads at start-up

Answers with the shipped settings: **unchanged** (`speed.json` `ladder.use = "off"`; the uncompressed pyramid holds the
same pixels; `compose_box` + `stretch_box` = the old `read_box`). `constants.json` and `rule/` are untouched (byte-identical).
Why: on the Jetson (4 Dec 2026, average per frame) CFOG took 3.2 s of 16.5 s, worst frame 22.5 s.

- `ladder.py` (new) + `speed.json` (new): map preprocessing resamples the map once onto a ladder of pixel sizes (1-32 m,
  4 steps per octave) -> `<preprocess>/low_alt/ladder/` (`g<gsd>.grey.npy` uint16 area means, the same composition as
  `read_box`; from 2 m also `g<gsd>.cfog.npy`, the level's CFOG with one stretch and one normaliser, uint8). Disk per
  100 km2: grey ~0.7 GB, cfog ~0.8 GB. Built in-process after whitening; a failure is logged, the partial folder removed, and
  `map_manifest.json` records `ladder: null`.
- `cfog.Reranker(ladder=, ladder_mode=)`: `grey` = windows cropped from the ladder (read replaced; same stretch and
  `cfog_t`), `cfog` = precomputed features straight into the NCC. The rerank pixel is rounded up to the ladder level
  (<= +19 %); windows lie on whole grid pixels and their true centre is used for the refined position (no bias). No level
  within one step -> the original reads. `read_box` split into `compose_box` + `stretch_box` (same numbers).
- `locate.py`: ladder memory-mapped in `load()` when `speed.json` `ladder.use` or env `GEOLOC_LOW_LADDER` is `grey` / `cfog`
  (missing ladder -> log line, original reads); `_preload()` loads the DEM tiles, the nadir / MaDCoW modules and each reader
  thread's map handles before READY (they used to load on the first frame); `trace["cfog_stats"]` = read / GPU split.
- `mapprep/q00_pyramid.py`: compression from `GEOLOC_PYR_COMPRESS` (`speed.json` `pyramid_compress`, now `none`).
- `code/pipeline_low.py` 1.1.0: the frame log line also prints the step seconds and the CFOG read / GPU split + source.

Checks (x86, CPU, synthetic 2 km map; `tests/low_alt`: 9 passed): a ladder crop on the grid equals `compose_box` exactly;
refine-pass rerank, true centre found and ranked first in every mode: read peak 0.960 / PSR 22.5 / 0.44 m vs grey 0.964 /
21.6 / 0.33 m (T = 200 m); read 0.951 / 29.1 / 0.62 m vs cfog 0.941 / 27.8 / 0.68 m (T = 280 m). Reader threads all hold
their map handles after `_preload`. Not checked here (no weights / CUDA on this laptop): full frames.

To do before switching it on: dev-set run with `GEOLOC_LOW_LADDER=grey` (then `cfog`) on the Jetson: answers, the frozen
rule's inputs (CFOG peak, PSR, margin), and the `cfog read / gpu` split in the log.

## 1.1.0 (2026-12-04): MaDCoW without torch, same answers

`prep_v2` runs MaDCoW (`GEOLOC_PREP_MADCOW=1`, the serve default from `constants.json`) on the new non-vendored
`low_alt/madcow_np.py` by default; `GEOLOC_PREP_MADCOW_IMPL=torch` selects the vendored `third_party/newprep/tirpp/madcow.py`
(unchanged). New modules `madcow_np.py`, `lbfgs_np.py`, `torch_numerics.py` are copies of high_alt 7.1.0's
`image_proc/tirpp/` files with only the imports changed (vendored `tirpp.geometry`, plain `cv2.remap` as the vendored
madcow.py, relative imports); `tests/high_alt/test_madcow_np.py::test_low_alt_copies_in_sync` keeps them identical.

Answers unchanged on the Jetson: on aarch64 the default numerics reproduce the Jetson torch wheel's float64 arithmetic,
so the warp's mesh, map_x, map_y and mask are bit-identical to the vendored madcow.py (checked under qemu cortex-a78ae
with the Dockerfile's wheel: `tests/jetson/madcow_bit_identical.py`; details in high_alt/CHANGELOG.md 7.1.0). The
optional frame cache key (`GEOLOC_PREP_CACHE`) now includes the implementation, so old cache entries are recomputed.

## 1.0.0 (2026-12-04): p1_pipeline (aquibvishesh @ 4f7a57d) ported to the Jetson

Source: IdeaforgeHP `p1_pipeline/` on branch `aquibvishesh` @ 4f7a57d ("unified, all altitudes"; here it answers the frames
below the `altitude_router.py` split). Validated there on Python 3.11, numpy 1.26.4, opencv-contrib-python-headless
4.10.0.84, torch 2.8.0+cu126 (`docs/lock-x86_64-union.txt`, copied for reference).
Target: Python 3.10.12, numpy 1.26.4, opencv-contrib-python-headless 4.10.0.84, torch 2.8.0 / torchvision 0.23.0 (Jetson
wheels), rasterio 1.4.4, scipy 1.15.3, pyproj 3.7.1. The library versions the source was validated on are the target's
(apart from the Jetson torch build), so the gap is Python 3.11 -> 3.10 only.

Same algorithm, thresholds, constants, answer rule and numerics as the source. OpenCV 4.10 behaviour (remap rounding to
1/32 px) is what the source was validated on, so nothing was "fixed" (cf. high_alt's `cv_compat`, not used here).

Layout (mechanical: module layout inside the package kept):

| p1_pipeline `code/` | container_jetson `code/` |
|---|---|
| `geoloc/` | `low_alt/` |
| `constants.json`, `rule/frozen_R2na_x3.json` | `low_alt/constants.json`, `low_alt/rule/` (byte-identical; SHA-256 `61d8a18c...3568`, `80562edd...9223`) |
| `mapprep/` (scripts `preprocess` runs) | `low_alt/mapprep/` |
| `preprocess` (script) | `low_alt/preprocess.py` (module), called by `code/preprocess` 7.1.0 after high_alt |
| `run` (serve protocol) | `code/run` + `altitude_router.py` (shared with high_alt) + new `code/pipeline_low.py` |
| `docs/` DECLARATIONS, PLATFORM_DIFFERENCES, PREPROCESS_README, DECISIONS, THIRD_PARTY.txt, licenses/ | `low_alt/docs/` (verbatim: they still use the source's names `geoloc/`, `code/constants.json`, `/data/models/samf`, ...) |
| `models/{samf,configA,thermal,torch,minima}/` | `models/low_alt/...` (mounted at `/data/models/low_alt`; see `models/README.md`) |
| `models/dem/` | `models/dem/` (shared with high_alt) |

Not ported (unreachable from `Localizer.load` / `Localizer.localize_one`, `preprocess`, and the four mapprep scripts it runs;
traced by import):
- `geoloc/thermal_prep_hook.py`: imported by nothing (the TP1 hook, replaced by `prep_v2`'s `GEOLOC_PREP_THERMAL`).
- `geoloc/netvlad_dinov2_embed.py`: imported by nothing (an experiment embedder).
- `geoloc/dinov2_vlad_embed.py`: imported only by `retrieval_model.get_embedder_cls` when `GEOLOC_RETRIEVAL_MODEL=dinov2`,
  which nothing here sets and `preprocess` strips from its children's environment. `retrieval_model.py` itself is kept
  (q02_tiles and run_with_configA use it); forcing that variable now raises `ModuleNotFoundError`.
- `geoloc/matchers/TEMPLATE.py`, `sift.py`, `minima_splg.py`, `minima_xoftr.py`: `constants.json` fixes the matcher to
  `minima_eloftr`; `matchers.load` imports only the module it is asked for. (`matchers/README.md` is kept verbatim and still
  lists them.)
- `mapprep/q01_queries.py`, `mapprep/q03_eval.py`: development evaluation (need the dev frames and truth); `preprocess`
  runs neither and nothing imports them.
- `harness_local/`, `README_FIRST.txt`, `docs/README_FOR_IMAGE_BUILDER.md` (the source zip's build notes: Python 3.11,
  its own layout; superseded by `container_jetson/README.md`), `code/requirements/` (copied to `docs/` for reference only;
  the image's pins are `container_jetson/requirements.txt`).
- Kept although not on the serve path, because a kept module still calls them: `third_party/uav_pipeline/pipeline/` (M1-M5,
  used by `uav_query.make_query` / its debug CLI) and `components/tad_upsampler/model.py` (`uav_query.load_tad`, only with
  `GEOLOC_TAD` on; `constants.json` sets it off).

### Changes, each with its check
1. `geoloc` -> `low_alt` everywhere outside `third_party/` and `docs/` (imports, `from geoloc import ...` in mapprep, and
   comments). Check: after reversing the rename and removing the header lines, `diff -r` against the source shows only the
   lines listed in 2-4 below.
2. Paths (`config.py`): `MAP` / `MODELS_ROOT` / `PREPROCESS_ROOT` / `IMAGES` read `GEOLOC_MAP_DIR` / `GEOLOC_MODELS_DIR` /
   `GEOLOC_PREPROCESS_DIR` / `GEOLOC_IMAGES_DIR` (the names `code/run` and high_alt use), default `$GEOLOC_DATA_ROOT/...`
   (default `/data`), so the per-folder variables win. `MODELS = <models>/low_alt`, `PREPROCESS = <preprocess>/low_alt`, new
   `DEM = <models>/dem`. `locate.py`: `CODE_DIR = low_alt/` (constants and rule moved in) and the DEM folder is `config.DEM`
   (the source's `<models>/dem`; `models` now means `<models>/low_alt`). mapprep: `common.REPO_CODE`, `learn_whiten`'s and
   `run_with_configA`'s sys.path entry = `code/` (two levels up). `uav_query.main --models` default -> `models/low_alt`
   (debug CLI). Check: arm64 image, folder overrides resolve in the parent and in a child launched with `env_for()`
   (`/tmp/MAP /tmp/M/low_alt /tmp/M/dem /tmp/P/low_alt`); `code/preprocess` on a synthetic map wrote the pyramid to
   `<preprocess>/low_alt/pyramid/` through the subprocess path.
3. `low_alt/preprocess.py` (from the `preprocess` script; same steps, flags, child environment, order, resume behaviour):
   - `env_for()` still strips every `GEOLOC_*` / `SAMF_*` / `NETVLAD_*` variable, then sets the source's set plus, new, the
     resolved `GEOLOC_MAP_DIR` / `GEOLOC_MODELS_DIR` / `GEOLOC_PREPROCESS_DIR`, so a child's `low_alt.config` names the
     same folders as the parent (the source stripped them: harmless at `/data`, wrong for local tests). Experiment switches
     (`GEOLOC_PREP_THERMAL`, `GEOLOC_RETRIEVAL_MODEL`, ...) are still stripped (checked).
   - the log function and log file come from `code/preprocess` (one `preprocess.log`; children's output appended as before);
     a failed step raises `RuntimeError` (source: `SystemExit`) so `code/preprocess` can carry on with high_alt's result;
     `map_manifest.json` gains `versions` (`low_alt.versions()`).
4. `__init__.py`: docstring (version, source, target, components, versioning rules), `__version__`, `versions()`.
   Every non-vendored module: one header comment line (version, source file, what changed).
5. Python 3.10: no change needed. Searched for `tomllib`, `ExceptionGroup` / `except*`, `typing.Self`, `datetime.UTC`,
   `StrEnum`, `TaskGroup`, `hashlib.file_digest`, `math.cbrt/exp2`, `operator.call`, `contextlib.chdir`, `match`
   statements, atomic regex groups, `itertools.batched`, `Path.walk`, `shutil.rmtree(onexc=)` and other 3.11+/3.12 APIs:
   none. `from __future__ import annotations` + `float | None` dataclass fields in `third_party/newprep/dem/ppt/dem_gate.py`
   are fine on 3.10. No numpy 2 API (`samf_embed.numpy_core_alias` is a no-op on 1.26.4, which has `numpy._core`).
   Vendored files: unchanged (`diff -r` against the source: identical).

### New outside low_alt/
- `code/pipeline_low.py` 1.0.0: `load()` = `low_alt.locate.Localizer().load()` (any exception: traceback to stderr, state None
  = no_match, the serve process keeps running); `localize_one()` applies `io.parse_row`'s conversions to the router's dict of
  strings (the router builds it exactly as `parse_row` does) and passes the router's image path, returns
  `(lat, lon, confidence)` or None; logs the answer, reason and time per frame. Nothing heavy at import time. stdout is
  redirected to stderr while low_alt runs (the source's `run` redirected it for the whole process).
- `code/preprocess` 7.1.0: high_alt, then low_alt; each failure logged with its traceback, the other still runs, exit 1
  if either failed. high_alt's part unchanged.
- `code/run` 1.2.0: docstring only.

### Shared process with high_alt (one serve process loads both)
- `Localizer.load()` sets `GEOLOC_PREP*`, `GEOLOC_PREP_THERMAL_CKPT`, `GEOLOC_CONFIGA_CKPT`, `SAMF_MATCHER_REPOS/WEIGHTS`,
  `TORCH_HOME` (= `<models>/low_alt/torch`), and `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` as defaults. high_alt reads none of
  them (it reads `PPT_DEVICE`, `PPT_REFINE_MIN_BLOCKS`, `HIGH_ALT_*`, `GEOLOC_*_DIR`) and does not use torch hub. No conflict.
- sys.path: low_alt adds `third_party/samf` (top-level `model`, `parser`), `<models>/low_alt/minima/repos/EfficientLoFTR`
  (top-level `src` and whatever else that checkout has at its root) at the front, and `third_party/newprep` (`tirpp`),
  `newprep/thermal` (`thermal_prep`, `restormer_arch`), `newprep/dem` (`dem_block`, `ppt`) at the end. high_alt imports only
  absolute `high_alt.*` names plus numpy / cv2 / torch / scipy / rasterio / pyproj, and the router loads high_alt first.
  No conflict (Python 3.10 has no stdlib `parser` module).
- Global torch state: none changed on this path (`load_tad`'s `torch.set_grad_enabled(False)` needs `GEOLOC_TAD` on;
  `q02_tiles`' `cudnn.benchmark` runs only in preprocess children). The CFOG reranker keeps a 4-thread pool for the life of
  the process.
- GPU memory: both pipelines stay resident on the 16 GB Orin (SAMF, DINOv2-B + LoRA, Restormer, ELoFTR here; Restormer and
  the coarse search in high_alt). **Not measured.**

### Verification (2026-12-04, laptop, arm64 image `team5624-jetson:7.0.0` under qemu)
- `py_compile` of every file under `low_alt/` plus `pipeline_low.py`, `pipeline_high.py`, `altitude_router.py`, `run`,
  `preprocess` with Python 3.10.12: 71 files, 0 failures.
- Import of every ported module and of every vendored module the serve path loads lazily (newprep `nadir`, `tirpp.*`,
  `thermal_prep`, `restormer_arch`, `dem_block`, `ppt.*`, TAD model, M1-M5): all OK. The SAMF network fails only on
  `timm` (not in that image yet; dependencies are pinned separately).
- CPU smoke test on a synthetic map and frame (PREP v2 with MaDCoW and Wallis "match", north-up, 256 px query, polarity
  inversion, 8-bit frame, flat-field, multi-crop cut, texture, CRS round trip, CFOG rerank with 4 reader threads,
  `cfog_t` / `ncc_t`, answer rule, whitening fit): source `geoloc` and port `low_alt` give identical SHA-256 for every
  intermediate result on Python 3.10.12 (MaDCoW succeeded, no fallback).
- `code/run serve`, `GEOLOC_ALT_SPLIT_M=300`, empty models dir: READY; a 100 m row answers `no_match` from low_alt (load
  failed: no map; with a synthetic map and fake tile banks it got as far as building SAMF and failed on `timm`), an 800 m
  row `no_match` from high_alt (no map). Tracebacks on stderr, exit 0.
- `code/preprocess`: empty map -> both pipelines logged as failed, exit 1. Synthetic map -> high_alt prepared, low_alt
  pyramid built under `<preprocess>/low_alt/pyramid/`, SAMF tile step failed on `timm` (logged with the child's
  traceback), exit 1. `run_with_configA.py q02_tiles.py` swaps in `ConfigADinov2Embedder`; `learn_whiten.py` wrote
  whitening files from synthetic banks.

### Not yet checked (to do)
- Anything with the real weights (not on this laptop): end-to-end answers vs the source on its dev frames, and on the
  Jetson GPU (fp16 autocast in SAMF, cuFFT/cuDNN numerics).
- Per-frame time on the Orin NX at 15 W against the 30 s limit (`constants.json` has no `max_seconds`, so the guard is
  25.5 s); start-up time with both pipelines and the low_alt warm-up within the 10 min limit; GPU memory with both loaded.
- Preprocessing time and size for the whole map on the organisers' server (the source never measured whole-map mode).
- Packages for the serve path not in the base image (see the port report / `container_jetson/requirements.txt`): `timm`,
  `peft` (+ `transformers`, `accelerate`, `safetensors`, `huggingface_hub`), `tqdm` (imported by SAMF's `aggregation.py`,
  not stubbed), `einops`, and whatever the EfficientLoFTR checkout imports (`kornia`, `loguru`, `yacs` per the source lock).

# Porting the PPT pipeline into `code/geoloc/`

Status: 2026-11-10. PRs 0-9 are merged into `dev` and are what the
mid-term submission was frozen from. PRs 10 onward are re-planned around
the `ideaforge_pipeline` v2 hand-off of 10 Nov, which supersedes the 8 Nov
one this plan was first written against. Nothing here has run on a Jetson
Orin.

The method comes from the team's `ideaforge_pipeline` folder (`ppt/`,
mid-term hand-off of 8 Nov 2026): flatten the thermal frame into a north-up
metric view, slide the whole of it over the satellite map with CFOG + FFT,
answer only when the match is confident and self-consistent. On the
organisers' 500 dev frames, with the search centre moved 50 m away from the
truth, it scored 0.959 with no wrong answers (laptop RTX 4060, not a
Jetson). Read that number as optimistic: the camera correction was fitted
on the other half of the same area (west/east split), but the gate
thresholds were chosen on these same 500 frames, and the committed
`camera_calib.json` was refitted on all of them. A 5 km search will score
lower. This plan ports the method, splits it into one folder per module,
and widens the search from ~70 m to the 5 km the evaluation needs.

## 1. What is ported, what is not

| Ported (the shipped `--no-fallback` path) | From |
|---|---|
| lens model | `ppt/camera.py` |
| rotations, mount, pixel <-> ground | `ppt/geometry.py` |
| PPT flattening | `ppt/rectify.py` |
| map reading, local metric frame | `ppt/geo.py`, `open_map` in `ppt/locate.py` |
| DEM heights | `ppt/dem.py` |
| camera correction from `camera_calib.json` | `Locator.frame_from_meta` in `ppt/locate.py` |
| CFOG + FFT dense search, crop test | `ppt/dense.py` |
| accept rule | `localize_cascade(dense="first")` in `ppt/pipeline.py` |

Ported later, off by default until a benchmark shows they help: the
LoFTR -> MatchAnything fallback (`ppt/match.py`) and DINOv2 tile
retrieval (`ppt/retrieval.py`). v2 recommends the point matchers OFF for
the final: they rescued 0 of the 500 dev frames, add wrong answers at
altitude, and are the slowest part on a Jetson.

Not ported: `calib.py`
(offline fitting tool), `synth.py` (test data; a small renderer lives in
`tests/geoloc/_synth.py`), `io_dji.py` (DJI files), `scoring.py` (covered
by `geoloc/camera.py`), the DJI adapter and the experimental `raw` /
`nadir` methods.

## 2. Layout: one folder per module

```
code/geoloc/
  lens/          Camera model: pinhole and fisheye, project / unproject
  attitude/      yaw/pitch/roll -> camera rotation, PS mount, boresight, pixel <-> ground
  rectify/       Window, footprint, one-remap flattening ("PPT")
  mapref/        LocalFrame (lat/lon <-> metres), map window reading, mosaics
  mapprep/       the prepared map: what code/preprocess makes, and how serve reads it
  terrain/       DEM ground height, Copernicus tile naming
  calibration/   camera_calib.json + metadata row -> Frame (camera, attitude, height)
  dense/         CFOG descriptor, FFT correlation, rotations, crop test, top-K peaks
  coarse/        the 5 km rough search: candidate places in a 10 km circle
  refine/        camera position and a small tilt correction from matched blocks
  gate/          match or no_match, confidence
  locate.py      the seam: Localizer wires the modules (PR 9)
  camera.py, config.py, io.py, preprocess.py   unchanged
```

Each folder holds an `__init__.py` that exports the public API, the code,
and a `README.md` (inputs, outputs, source file, what changed in the port).
Tests mirror it under `tests/geoloc/`.

Rules every module follows (from `CLAUDE.md` and the SPEC):

- `cv2`, `torch`, `rasterio`, `pyproj` and `scipy` are imported inside the
  functions that use them, so `code/run` reaches `READY` even when one of
  them is broken.
- Logs go to stderr. Nothing but `RESULT` lines on stdout.
- No state derived from a test image survives the image (SPEC section 6).
- Written for the image's versions: Python 3.10, numpy 1.26.4,
  OpenCV 4.10.0.84, torch 2.8.0.

## 3. How the map is read (`mapref/`)

All work happens in a local north/east metric frame centred on a chosen
point. The map is never warped as a whole; each window is resampled on
demand.

1. A `Window` is a north-up pixel grid at a chosen GSD with a known origin
   pixel (N = E = 0).
2. `LocalFrame(lat0, lon0, map_crs)` finds the origin in the map CRS with
   pyproj, then measures where 10 m true north and 10 m true east land: a
   2x2 matrix `J`. Every grid pixel maps by `xy = xy0 + J [N, E]`. This
   absorbs grid convergence (true vs grid north) and UTM scale.
3. The GeoTIFF's affine transform is inverted: grid pixel -> fractional
   raster (col, row).
4. Only the bounding box is read with rasterio (`boundless=True`, zero
   outside the map), averaged down while reading when the window is
   coarser than the map (`Resampling.average`, factor ~ GSD ratio / 1.25).
5. `cv2.remap` (bilinear) puts the box on the north-up grid.
6. Map pixels equal to 0 are "no data"; a valid mask travels with the
   image.
7. Several files: `MosaicRaster` samples each file touching the window; the
   first file wins where they overlap.

Limits at 5 km, handled by the design in section 4: a 10 km window at
0.56 m/px is ~18k px (over `Window`'s 8192 px cap); a decimated 10 km read
of an uncompressed map without overviews pulls ~2.5 GB per image after the
page cache is dropped; `J` is linear around its origin (~1-2 m error at
5 km), so the fine stage re-centres on each candidate.

## 4. The 5 km design (PRs 16-17)

```
preprocess:  /data/map -> pyramid 0.56 / 1.12 / 2.24 / 4.48 m + CFOG feature map
             on 2 m cells (deterministic, geoloc/mapprep) -> /data/preprocess
map release: scripts/fetch_dem.py -> Copernicus GLO-30 tiles -> models/dem/

serve, per image:
  calibration   camera correction, attitude, height above ground (DEM at lat_sc)
  COARSE        flatten at the coarse GSD -> CFOG + FFT over the 10 x 10 km square
                around lat_sc (pyramid level held in RAM, GPU FFT) -> top-K peaks
  per candidate height above ground from the DEM at the candidate, LocalFrame
                re-centred there, FINE dense search (~70 m window, raw map) + crop test
  GATE          geoloc.gate.AREA: score >= 0.10 AND crop spread within
                max(0.5 sigma, 4 frame px) AND 0.03 over the runner-up (0.01 when
                strong); when that refuses, whole-window block agreement (12, 8)
  RE-CHECK      +-250 m around the winner before answering; move to a clearly
                better spot, refuse when that spot cannot itself be answered
  (optional)    point-matcher fallback / verifier, off by default
```

The coarse stage needs no model. v2 settles the shape of it: the rough
search reads the precomputed feature map, runs on the GPU over a few
height bands, tries 9 headings (-12..+12 deg in 3 deg steps) because some
flights have a compass ~12 deg out, and keeps 16 candidates. The true
place is among those 16 for 99 % of the dev frames. Candidates are checked
best-first and the walk stops early only once one is clearly right and at
least 4 have been checked -- an earlier version stopped after 1 and was
fooled by look-alikes on an independent region. A 78 km^2 search area has far more lookalikes than a 70 m window,
so the gate is tuned for zero wrong answers: `no_match` when unsure.

Unverified: FFT time and memory on the Orin GPU; whether the scipy CPU
path fits in 30 s (if not, the coarse level drops to 4 m/px).

## 5. Weights for the optional fallbacks

The dense path needs no weights. Everything below goes into `models/`
(gitignored, frozen with the solution), loaded offline. Ship only what
PR 15 proves useful: weights count toward the storage tie-breaker.

| Model | Role | Get it | Keep | Size |
|---|---|---|---|---|
| LoFTR outdoor (kornia) | fallback stage 1 | `http://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt` -> `models/loftr/loftr_outdoor.ckpt` | the `.ckpt` | 46 MB |
| MatchAnything-ELoFTR | fallback stage 2 | `hf download zju-community/matchanything_eloftr --local-dir models/matchanything_eloftr` | `config.json`, `model.safetensors`, `preprocessor_config.json` | 64 MB |
| DINOv2-small | coarse retrieval (PR 14 only) | `hf download facebook/dinov2-small --local-dir models/dinov2-small --include "*.json" "model.safetensors"` | same three files | 88 MB |

All Apache-2.0. Not needed: MINIMA-LoFTR, plain EfficientLoFTR,
DISK + LightGlue (experiments only, all scored lower). Never DINOv3 (its
licence bans military use). kornia's `pretrained="outdoor"` downloads at
run time, so the port builds `LoFTR(pretrained=None)` and loads the
checkpoint; MatchAnything needs transformers >= 4.56 (its config says
`4.56.0.dev0`).

## 6. Library versions

The code is written for the image, not the other way round.

| Package | Pin | Pipeline used | arm64 cp310 wheel |
|---|---|---|---|
| Python | 3.10 | 3.11 | - |
| numpy | 1.26.4 (base, frozen by `PIP_CONSTRAINT`) | 2.4.6 | base |
| opencv-contrib-python-headless | 4.10.0.84 (base) | 5.0.0.93 | base |
| torch | 2.8.0 Jetson wheel (base) | 2.14.1 | base |
| scipy | 1.15.3 (PR 7) | 1.17.1 | yes, manylinux2014 |
| rasterio | 1.4.4 (PR 4) | 1.4.4 | yes, manylinux_2_28 (1.4.3 has none) |
| pyproj | 3.7.1 (PR 4) | 3.7.2 | yes |
| kornia + kornia_rs | 0.8.1 + 0.1.9 (PR 13) | 0.9.0 | yes (kornia_rs) |
| transformers | 4.56.x (PR 13, exact pin checked then) | 5.22.2 | pure Python; tokenizers abi3 |
| pandas, matplotlib | dropped | used | - |

Every pin is checked before it is committed with
`pip download --no-deps --only-binary=:all: --platform manylinux2014_aarch64 --python-version 310 <pkg>==<ver>`
(rasterio uses `--platform manylinux_2_28_aarch64`). Each dependency PR
needs an image rebuild, which only the PC can do in reasonable time.

## 7. The stack

Each PR's base is `dev` unless it names another. Merge with merge commits
(a squash forces a rebase of everything stacked above it). The competition
rule stands: nothing reaches `main` until it has been tested.

### Merged (the mid-term submission)

| # | Branch | What |
|---|---|---|
| 0-8 | `feat/port-plan-ci`, `feat/geoloc-{lens,attitude,rectify,mapref,terrain,calibration,dense,gate}` | one folder per module, each with golden-fixture parity against the original |
| 9 | `feat/geoloc-locate-fine` | the fine path wired into `Localizer`; CUDA warm-up before READY |

Those branches are deleted; their work is in `dev` and the freeze they
produced is tagged `freeze-20261110-0147`
(`700d67fa31ab2d6e1f235f85b9a1b9f688f061472722584be2077e29c69bc317`).
Two branches that were never merged are kept as tags rather than branches:
`archive/exp-samf-eloftr` (the SAMF + ELoFTR cascade experiments, which the
v2 area search supersedes) and `archive/integration-rehearsal`.

### What v2 changes about the rest of the plan

The 8 Nov hand-off had no 5 km search and scored 0.959 in near mode. The
10 Nov one has both, measured on the same 500 dev frames (laptop RTX 4060,
**not a Jetson**):

| | 8 Nov | 10 Nov |
|---|---|---|
| near mode | 0.959, 0 wrong, ~4 s/frame | **1.000**, 0 wrong, ~0.3 s/frame |
| 5 km mode | not implemented | **0.974**, 0 wrong, 97 % answered, 7.3 s typical |

Read the 1.000 as the easy case: one small town, one take-off site, a
precise map and a search centre within 50 m. The 5 km figure and the
independent sets (Thermal-UAV China 0.97 near / 0.79 at 2 km; NASA
high-altitude renders 0.4-0.9) are the honest expectation.

Three things in v2 were not in the original plan at all: the
identical-answer speed-ups (`docs/speed_porting_notes.md`), the wide
heading range, and the tilt refinement, which this plan had listed as "not
ported".

### Planned

| # | Branch | What | Depends on |
|---|---|---|---|
| 10 | ~~`feat/geoloc-shared-fft`~~ **merged** | shared map-side FFTs, radix-friendly transform lengths, GPU-resident search, the `setdefault` bug that silently recomputed the map features | - |
| 11 | ~~`feat/geoloc-gate-5km`~~ **merged** | sigma-scaled crop limit, the stricter 5 km rule set, block agreement | - |
| 12 | ~~`feat/geoloc-map-pyramid`~~ **merged** | map pyramid + CFOG feature map in `code/preprocess`, deterministic | - |
| 13 | `feat/geoloc-near-v2` | headings -12..+12 deg coarse-to-fine, and the two-resolution near search | 10 |
| 14 | `feat/geoloc-near-v2` | tilt refinement from matched blocks, above 300 m only | 10 |
| 15 | `feat/geoloc-near-v2` | a hard per-image deadline that degrades to the best answer so far | 10 |
| 16 | `feat/geoloc-coarse` | the 10 km rough search: height bands, 9 headings, 16 candidates | 12 |
| 17 | `feat/geoloc-locate-5km` | coarse -> re-centre -> fine -> gate, with the re-check around the winner; the 5 km path is on by default and disarms without `/data/preprocess` | 11, 16 |
| 18 | `feat/dev-eval` | dev metadata with 0-5 km offsets; re-measure every threshold in THIS repo | 17 |

PR 10 is the one that matters for the latency the graded run exposed: the
emulated run lost 66 of 500 answers to the 30 s limit with a median of
21.9 s, and every one of them had a correct match behind it.

Why 13-15 come after 10: they all edit `dense/search.py`, which 10
restructures. They land as one branch, because they are one change --
the wide heading set is only affordable with the coarse-to-fine walk, the
walk is only affordable with the two-resolution search, and all three
want the deadline behind them (`docs/decisions.md`, 2026-11-10).

## 8. At map release (the 24-48 h window)

1. `python scripts/fetch_dem.py --map map/ --out models/dem` (map extent +
   5 km margin).
2. Download the fallback weights only if PR 15 showed they help.
3. Run `code/preprocess` through the harness (`--run-preprocess`).
4. Dev-set evaluation with the search centre moved 0-5 km.
5. Freeze, declaring the DEM:
   `scripts/freeze.sh --team <id> --image idea4g:final --public-datasets "Copernicus DEM GLO-30"`
   (the flag `kit/tools/freeze.py` takes; it must match the report).

## 9. Dynamic workflows

Where parallel work pays off in this stack:

- **Porting PRs 1-8.** lens, terrain and dense depend on nothing;
  attitude, rectify and mapref depend only on modules below them. They
  can be ported in parallel, one worktree each, and stacked in order.
  In practice the chain was short enough to port in sequence.
- **Verification of every PR, in parallel.** One independent review
  against the pre-merge checklist and SPEC section 6, including the test
  suite at every intermediate commit; one adversarial review that runs
  the original `ppt/` and the port side by side on edge-case inputs.
  Findings are fixed in the commit they belong to before the stack is
  pushed.
- **PR 15 sweeps.** Gate thresholds and coarse pyramid GSD, one run per
  setting, on the PC where the dev set is.

## 10. Not verified anywhere yet

- Speed and memory on the Orin; the 10 km FFT on the Orin GPU. Whether the
  GPU is reachable at all from inside the official container is an open
  question to the organisers; a PyPI aarch64 torch is CPU-only on a Jetson,
  so the image must carry the JetPack build and the container must start
  with the NVIDIA runtime.
- Image builds with the new pins.
- Any score with the search centre up to 5 km off, measured in this repo
  rather than inherited from the pipeline folder (PR 18).
- Every threshold ported from v2. They were measured on the pipeline's own
  code on a laptop RTX 4060, not on this port and not on an Orin.

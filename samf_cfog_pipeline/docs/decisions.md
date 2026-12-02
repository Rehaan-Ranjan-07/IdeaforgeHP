# Decisions

Why the repo looks the way it does. Append; do not rewrite history. Each
entry names the SPEC section it answers to, and says what is verified and
on what hardware.

## 2026-11-06 — the kit is vendored, not forked

`kit/` is the organizers' team kit, committed verbatim at
`EXPORTED_FROM` commit `c0ad0c5b74420e425f8215b08a3079a1ed00f9f5`. Nothing
in it is edited, ever. `interface/SPEC.md` says it outright: "If one of
these tools disagrees with this file, this file is correct." Our tools call
into the kit's; they never replace it. `tests/test_build_contract.py`
fails if `git status` reports a modification under `kit/`.

The kit ships `base/build.sh` without the executable bit, so every call
goes through `bash kit/base/build.sh ...`.

## 2026-11-06 — container/Dockerfile is the kit's starter Dockerfile

The starter Dockerfile already solves the two-architecture problem:
`ARG BASE_IMAGE` plus `FROM base-${TARGETARCH}` and separate
`TORCH_WHL_ARM64` / `TORCH_WHL_X86` ARGs. One file builds both. We kept its
ARG names rather than inventing our own, because `kit/base/build.sh`
**aborts a starter build if any ARG default differs from
`kit/base/versions.env`**, comparing against the exact string `ARG K="V"`.
Only the comment header and `requirements.txt` are ours.

To move a pinned version: change `kit/base/versions.env` upstream. Never
change the Dockerfile alone — `tests/test_build_contract.py` catches that
in a second instead of 40 minutes into a build.

## 2026-11-06 — the repo root is the freeze root

`kit/tools/freeze.py` packs exactly `code/`, `models/` and `preprocess/`
from the folder it is given. So `code/` lives at the repo root and
`frozen/` lands there too (gitignored). No wrapper directory.

## 2026-11-06 — a failed start-up serves no_match instead of crashing

SPEC section 3: a crashed start-up is one of the "three failures in
sequence" that make **all the remaining images** `no_match`. Crashing and
degrading both score 0 for the affected images, but degrading keeps the
process alive, keeps `serve.stderr.log` readable, and lets a later image
be answered if the fault was transient. `code/run` therefore catches a
start-up exception, logs it loudly, and still prints `READY`.

## 2026-11-06 — every named row gets an answer

The filename is read on its own, before the rest of the row is parsed,
because `filename` is always the first column. A row we cannot parse still
gets `RESULT,<name>,no_match,,,`. The alternative — printing nothing — is
far more expensive: no answer within 60 s restarts the container and counts
toward the three failures. Covered by
`tests/test_serve_protocol.py::test_a_malformed_row_still_gets_an_answer`.

## 2026-11-06 — our metres are the scorer's metres

`geoloc.camera.metres_per_degree` converts on the **sphere**
(R = 6371008.8 m), matching `kit/harness/score.py`'s haversine, not on the
WGS84 ellipsoid. Ellipsoidal degrees differ by about 0.4 %, which is
roughly 20 m at the 5 km search radius — past 2 sigma at most altitudes,
i.e. real points thrown away for nothing. Covered by
`tests/test_scoring_math.py`.

## 2026-11-06 — what is verified, and where

Verified on this laptop (no NVIDIA GPU — Intel UHD only):
- `pytest`: 33 tests. The serve protocol end to end against `code/run`,
  per-image independence, the scoring maths against `kit/harness/score.py`,
  and the Dockerfile pins against `versions.env`.
- `kit/harness/make_sample_data.py`, `kit/interface/validate_output.py` and
  `kit/harness/score.py` all run on this machine's Python 3.14.

NOT verified anywhere yet, and flagged as such until it is:
- Any Docker build of `container/Dockerfile`, on either architecture.
- `scripts/build_pc.sh`, `build_arm64.sh`, `eval_pc.sh`, `freeze.sh`.
- Anything about CUDA, cuDNN, TensorRT, GPU memory, power or latency.

The published arm64 base is not loaded here yet, so `--check-base`, the
arm64 team-image build and every harness run are blocked on it.

## 2026-11-07 — DNS is hardened at build time, because it cannot matter at run time

Two x86-twin base builds died on DNS. The first resolved
`developer.download.nvidia.com` to a bogus address and timed out on every
`.deb`; the second never fetched the apt index and reported `Unable to
locate package` for the whole TensorRT set. Neither was a version problem
— the first run had already resolved the exact package URLs.

Root cause: containers do not use systemd-resolved. The host's
`/etc/resolv.conf` is the `127.0.0.53` stub, which is meaningless inside a
container, so Docker hands containers the raw upstream resolver from
`/run/systemd/resolve/resolv.conf`. The host keeps a cache and a fallback;
the container gets one server and neither. On the mobile link we were on,
that server stuttered under the load of a 1.4 GB pull plus dozens of
`.deb` fetches.

Scope: **this is a build-time concern only.** The evaluation runs with
`--network none` (SPEC section 2) and resolves nothing, so no submission
can be affected. What is at risk is the team image build and the
`code/preprocess` run in the 24-48 h window after the map release, where
hours lost are not recoverable.

Three defences:
- `need_working_dns` in `scripts/_lib.sh`, called by both build scripts:
  resolves all of `BUILD_HOSTS` from inside a container before the build
  starts, and warns when containers have a single resolver. Add any new
  download host to that list.
- `container/Dockerfile` step 0: `Acquire::Retries "5"` plus timeouts, and
  `PIP_RETRIES` / `PIP_TIMEOUT`. Affects the build only; it changes
  nothing at serve time.
- `scripts/setup_docker_dns.sh`: merges redundant resolvers into
  `/etc/docker/daemon.json`, verifying each answers first, backing up the
  old file, and restarting Docker. Needs sudo, so it is never run
  automatically. Run it on every build machine before the map release.

Verified on this laptop: the preflight correctly flags the single-resolver
condition and resolves all seven build hosts inside a container;
`setup_docker_dns.sh --dry-run` validates the three resolvers and prints
the merged JSON. The Dockerfile changes are NOT verified — no image has
been built yet.

## 2026-11-07 — setup_docker_dns.sh is an opt-in remedy, not a setup step

First written as a required one-time step on every build machine. That was
wrong. A teammate's Fedora box builds fine untouched, and the script would
have made it worse, because setting the daemon's `dns` key **replaces** the
container resolver list rather than adding a fallback. Replacing a working
resolver breaks every network that depends on the local one:

- firewalld (default on Fedora/RHEL) can block the container bridge from
  reaching external resolvers, so public DNS fails where the local one
  worked;
- IPv6-only networks with NAT64/DNS64 need the local resolver to synthesise
  AAAA records, which a public resolver will not do;
- split-horizon and corporate DNS resolve internal names public resolvers
  have never heard of;
- some networks block outbound port 53 to anything but their own resolver.

It is also written for rootful Docker CE and its `/etc/docker/daemon.json`.
Rootless Docker (`~/.config/docker/daemon.json`, `systemctl --user`) and
podman (`/etc/containers/containers.conf`) keep that setting elsewhere, so
it silently does nothing there.

So: `need_working_dns` stays in both build scripts, because detecting a
real failure in two seconds costs nothing and is always correct. It is now
silent when DNS is healthy — it previously warned about a single resolver
even when every host resolved, which is noise, since one resolver that
works is fine. The remedy is offered only when resolution actually fails,
and its header documents when not to use it.

The general lesson: our machines differ, so prefer detecting the real
condition over prescribing a fix for a condition most machines do not have.

## 2026-11-09 — the PPT pipeline is ported as one folder per module, in a PR stack

The method is the team's `ideaforge_pipeline` (`ppt/`), not new work. It
is ported into `code/geoloc/` with one folder per module (`lens/`,
`attitude/`, `rectify/`, `mapref/`, `terrain/`, `calibration/`, `dense/`,
`gate/`), each landing as its own PR on top of the previous one. The plan,
the 5 km design and the weight list are in `docs/port_plan.md`.

- SPEC section 2: written for the image's versions (Python 3.10, numpy
  1.26.4, OpenCV 4.10), not the pipeline's (3.11, numpy 2.4, OpenCV 5).
- SPEC section 3: heavy imports stay inside functions; logs go to stderr.
- SPEC section 6: nothing derived from one test image survives into the
  next.

CI (`.github/workflows/tests.yml`) runs pytest on Python 3.10 with the
image's pins for every PR, whatever its base branch, because stacked PRs
are based on each other rather than on `dev`. `tests/requirements.txt` is
the single test environment; a contract test keeps its numpy and OpenCV in
step with `kit/base/versions.env`.

Verified on this laptop: pytest on Python 3.10.22 with numpy 1.26.4,
opencv-contrib-python-headless 4.10.0.84. NOT verified: the workflow on
GitHub until the first PR runs it; anything on a GPU or an Orin.

## 2026-11-09 — the gate keeps the pipeline's fixed thresholds, for now

`CLAUDE.md` asks for a confidence gate built on `geoloc.camera.sigma_m`
and `points_for_error`, not on hand-tuned thresholds. `geoloc/gate` keeps
the pipeline's fixed thresholds instead (peak score >= 0.08 and crop
spread <= 20 m). Why:

- Parity first. These are the thresholds behind the pipeline's measured
  numbers, and the port is checked against the original decision code.
  Changing them in the same step would make that check meaningless.
- 20 m sits inside every scoring band that matters. The smallest sigma
  is 8 m (SPEC scoring, GSD floor at 100 m), so 8 sigma is at least 64 m.
  A spread of 20 m is about 2.5 sigma at worst.
- The score threshold has no sigma equivalent: it is a property of the
  descriptor correlation, not of distance.

Caveat: both thresholds were chosen on the same 500 dev frames they were
measured on (search centre within 50 m), so the pipeline's 0 wrong answers
are in-sample. PR 15 re-tunes the gate on dev runs with the search centre
moved 0-5 km. It also decides whether the spread limit should scale with
`sigma_m(meta)`, and sets the 5 km uniqueness threshold, which ships off
until then. Not verified anywhere beyond the laptop CPU tests.

## 2026-11-09 — the fine path: two windows, and which one may be padded

`geoloc.locate.Localizer` now answers for real: flatten the frame
(`geoloc.rectify`), sample the map on the same grid (`geoloc.mapref`),
slide one against the other (`geoloc.dense`), accept or not
(`geoloc.gate`). The map position of the frame's origin pixel is the UAV
(SPEC section 3: lat/lon is the position of the UAV, not of the image
centre).

The two windows are not the same window, and that is the whole geometry:

- The **frame** window is the bare footprint —
  `footprint_window(cam, R_nc, h, gsd, max_off_nadir_deg=60)`, no
  `margin_m`, no `include_uav`. The point below the UAV may fall outside
  it; `window.origin_px` is still where that point is, and the dense
  search is content to report a peak outside its own template.
- The **map** window is that same footprint grown by the search radius,
  with the nadir point included, on the same grid, its origin at the
  search centre.

`ppt/pipeline.py` (`localize_dense`, `reference_window`) is the original
this reproduces. Measured here on the development frames, search centre
moved 50 m from the truth:

| frame window | accuracy |
|---|---|
| the bare footprint (shipped) | **0.959** (500 frames) |
| `margin_m=70, include_uav=True`, i.e. padded to the map window | 0.000 (150 frames) |
| `include_uav=True` only | 0.957 (150 frames), same as the shipped path on those frames |

A frame window with the search margin on it is the expensive mistake: the
template grows to the size of the map window, there is nothing left to
slide, and every answer the gate lets through sits at the search centre —
on the development set that is the truth, in the evaluation it is up to
5 km away. `include_uav` alone changes nothing measurable on this set,
because these frames are near enough to nadir that the nadir point is
already inside the footprint; it stays off because the original has it
off and because an off-nadir frame would pad the template with invalid
area for no gain.

Other choices in this step:

- `SEARCH_M = 70 m`. The pipeline's dense stage used 30 m; 70 m covers
  the dev offsets with the same peak quality and still fits a window of a
  few hundred pixels. It is **not** the SPEC's 5 km: a true position much
  further than 70 m from `lat_sc`/`lon_sc` is outside the map window and
  the gate answers `no_match` — 0 points, not −20. The coarse search is
  PRs 10-12 of `docs/port_plan.md`.
- The DEM is read at the search centre, passed explicitly as
  `build_frame(..., at=(lat_sc, lon_sc))`. That is exact on the dev set
  (where `lat_sc` is the truth) and up to 5 km off in the evaluation, so
  PR 12 reads it again at each coarse candidate.
- `load()` never raises (SPEC section 3: a failed start-up is one of the
  three failures in sequence that forfeit every remaining image). A
  missing map or calibration leaves a Localizer that answers `no_match`
  for every image; a missing DEM only costs height accuracy. `load()`
  also calls `geoloc.dense.device()` and runs a small fixed-shape warm-up
  FFT, so the CUDA context is paid for before READY rather than inside
  the first image's 30 s.
- `localize_one()` catches everything and returns `None`. Nothing it does
  writes to the Localizer (SPEC section 6); the map, DEM, calibration and
  device chosen in `load()` are the only state, which section 6 permits
  ("your solution can keep data from the map or from your own folders in
  memory between images"). A test asserts the instance dictionary is
  unchanged across images and that a failed frame between two good ones
  changes neither answer.
- The calibration's `map_offset_ne_m` is **not** applied. It is (0, 0) in
  the shipped `camera_calib.json`; `load()` warns loudly if a future one
  sets it.

Measured on an x86 PC with an NVIDIA GPU, all 500 development frames,
search centre moved 50 m from the truth (the dev set's `lat_sc` equals the
truth, so scoring against it measures nothing):

| | |
|---|---|
| accuracy | 0.959 (4794 / 5000 points) |
| answered | 483 / 500, `no_match` 17 |
| wrong answers (> 8 sigma, −20 each) | **0** |
| error of the answered | median 2.7 m, p90 5.6 m, max 14.8 m |
| latency per image | median 0.72 s, max 1.33 s |

**Not a Jetson number.** Nothing here was measured on an Orin: that GPU is
much slower and shares its 16 GB with the CPU, so neither the latency nor
the CUDA path says anything about the 30 s budget or the memory on the
target device.

## 2026-11-10 — the gate gets the measured 5 km rules, and a sigma-scaled crop limit

The scoring bands (`kit/harness/score.py`, mirrored by
`geoloc.camera.sigma_m` / `points_for_error`): an answer beyond 8 sigma
costs −20 and `no_match` costs 0, so every threshold here is chosen to
refuse rather than guess. SPEC section 3 is what the refusal becomes on
the wire — one `RESULT,<filename>,no_match,,,` line, never silence.
`geoloc/gate/rules.py` now carries two parameter sets.

`SHIPPED`, the near rule, is unchanged except that its crop ceiling can
grow with the frame's scoring sigma: `max(20 m, 2.4 * sigma_m)`, the
reference pipeline's `--crop-sigma 2.4` (`PIPELINE.md` section 5 lists it
as recommended on). The term applies **only when a sigma is passed to
`decide()`**. That keeps the `golden/gate.npz` parity honest — the fixture
pins the original `localize_cascade` on a grid of scores and spreads, with
no sigma anywhere — and leaves `geoloc.locate` answering exactly as it did
before this change. Turning it on in `locate.py` would change the shipped
near-search behaviour on evidence we have not reproduced here, so it waits
for the PR 15 sweeps.

`AREA`, the 5 km rule, is new and unused until the coarse search lands
(PR 12 of `docs/port_plan.md`): score >= 0.10, crop spread within
`max(0.5 * sigma, 4 frame pixels)`, the best candidate must beat the
runner-up by 0.03 in score or by 0.01 when it is strong (>= 0.15), and
when that refuses, block agreement — >= 12 of 36 blocks agreeing and >= 8
more than the next candidate. Ported from `area_localize` in
`ideaforge_pipeline/ppt/area.py` with the arguments `ppt/locate.py`
passes. Only the *decision* is here; the block matching belongs to the
dense and coarse modules.

Where the numbers are from: on dev frames with a 5 km start, the near
rule's 0.08 / 20 m answered 14 of 60 wrongly, which is what the stricter
set is for. The block thresholds come from all 500 dev frames
(`a8_block_rule.py`): the true candidate gets a median of 25 agreeing
blocks (p10 17) and a look-alike a median of 2 (p99 12), so 12 is the
look-alikes' 99th percentile; (12, 8) took the 5 km score from 0.759 to
0.861 with 0 wrong answers in both halves of the map. The strong margin is
0.01 rather than 0 because at 0 a look-alike beat the true spot by 0.0045
on dev frame 34c7816c and was answered.

The two sets are not equally earned, and the docstring says so: the near
thresholds were chosen on the same 500 dev frames they are quoted on —
in-sample. The 5 km ones were not; the pipeline chose on 200 photos and
scored 0.973 with 0 wrong answers on the other 300.

**None of this has been re-measured in this repo**, and nothing has run on
an Orin. What is verified here is the contract: 192 tests on the laptop
CPU, including the unchanged `golden/gate.npz` parity.

Two smaller choices. `AREA` has no flat crop ceiling (`crop_max_m = 0`),
so a caller that forgets the sigma gets `no_match` rather than a guess.
And a sigma, frame GSD or block count that is not a finite number >= 0 now
gives the reason `bad_input` and refuses: an infinite sigma would
otherwise make the crop limit infinite and switch the crop test off
silently, which is the one failure this module must not have. The untuned
`min_unique_ratio` placeholder is gone, replaced by the measured
score-difference margin it was standing in for.
## 2026-11-10 — the prepared map: a pyramid and a CFOG feature map

SPEC section 4 lets us preprocess the map on any hardware, with any method,
training included, on one condition: "the preprocessing must be **fully
automatic**", and "the organizers can run it again from your frozen files
on their own hardware. This second run makes sure that the preprocessing is
automatic and gives the same result."

`code/preprocess` now writes two products and a manifest into
`/data/preprocess`, ported from `ideaforge_pipeline`
`scripts/prepare_map.py` and `ppt/featmap.py`:

- **a pyramid**, `pyramid/<stem>.{base,x2,x4,x8}.tif`, plain k x k block
  averages of each map file at 0.56, 1.12, 2.24 and 4.48 m. The 5 km search
  has to look at 10 x 10 km per image; at the map's 0.28 m that is 1.3
  gigapixels, past `rectify.Window`'s 8192 px cap and about 2.5 GB of
  reading per image after the page cache is dropped (SPEC section 2).
- **a feature map**, `featmap/cfog_2m.tif`, the CFOG descriptor of the
  whole map pooled onto 2 m cells, nine bands of uint8. The map does not
  change between images, so its half of the coarse correlation is computed
  once here instead of once per image.
- **`map_manifest.json`**, which names both and the map they came from, and
  which `geoloc.mapprep.PreparedMap` checks at serve start-up. A pyramid
  built from a different map would put every answer kilometres out, and
  that is −20 points an image where `no_match` is 0, so the check is not
  optional; the start-up is the one moment that is not timed.

Determinism is the whole design constraint. Every parameter is a module
constant and is written into the manifest, every input list is sorted, and
nothing written carries a clock, a host name, an absolute path or a
duration — the durations go to stderr, and the organisers time their own
re-run anyway. Two deliberate changes to what was there before: the
`preprocess.log` is truncated and timestamp-free rather than appended to
with `time.strftime`, which could never have survived the comparison; and
the manifest no longer records the absolute `models_dir`.

The feature map is stored **uncompressed**. Deflate would roughly halve it,
but the coarse search reads most of the raster for every image, and total
latency is the first tie-breaker while storage is only the second.

The storage bill is real and is not settled here. On the mid-term reference
map (two Cartosat-3 scenes, together about 21 x 37 km) the pyramid is
7.8 GB uncompressed, of which 5.9 GB is the 0.56 m `base` level alone, and
the 2 m feature map is 1.8 GB — against a last freeze of 1.39 GB in total.
Nothing in the shipped method reads the 0.56 m level yet, so `base_gsd_m=0`
drops three quarters of the pyramid in one line, and `cell_m` scales the
feature map by its square. PR 15 measures which of them earns its bytes;
this is to be decided before the freeze, not after.

Not ported, and deliberately out of scope: the DEM download, the Sentinel-2
map-shift check and the relief check of `prepare_map.py --region`. They
need network, which the preprocessing container does not have, and the DEM
already ships in `models/dem/` (`scripts/fetch_dem.py`, see
`code/geoloc/terrain/README.md`).

Verified on this laptop (Intel UHD, no NVIDIA GPU) against synthetic 0.28 m
scenes only: the georeferencing round-trips at every level, the feature
map's blank cells are exactly the ground no scene covers, and two runs in
two processes, from two working directories with two `TMPDIR`s, produce
byte-identical output. **There is no organiser map on this machine and no
Jetson Orin**, so no figure for the real map's size, the preparation time
or the serve-side read cost has been measured.

## 2026-11-10 — the near search catches up with the v2 pipeline

PRs 13-15 of `docs/port_plan.md`, on one branch because they are one
change: the wide heading set is only affordable with the coarse-to-fine
walk, the walk is only affordable with the two-resolution search, and all
three want the deadline behind them. SPEC sections 3 (the 30 s limit and
the failure ladder), 6 (per-image independence) and the scoring table.

**Wide headings.** `-12..+12` deg in 1.5 deg steps replaces `-3..+3`.
Some dev flights carry a compass ~12 deg out and the narrow set simply
missed them; the reference pipeline scored 0.959 in near mode with the
narrow set and 1.000 with the wide one. Seventeen tries by brute force
roughly doubles the frame time, so `dense.match_dense(search="c2f")`
walks the grid coarse to fine instead: every 2nd rotation and scale
first, then a climb to the best neighbour. `search="grid"` stays the
function's default and is what `golden/dense.npz` pins, so the parity
fixture still holds bit for bit; `locate.py` is what chooses `"c2f"`.

**Two resolutions.** Below 1 m per frame pixel the search runs at 1.0 m
over the whole 70 m window, then re-runs the winning heading alone at the
frame's own resolution in a window of ±(3 coarse px + 5 m). The cost it
removes grows at LOW altitude: the flattened frame is ~400 px at any
height, but 70 m of margin is 280 px per side at 0.5 m/px. The crop
spread stays the coarse one, because the crop limit is in metres either
way.

With the FINAL RULE of the reference pipeline's validation section, which
is not optional and is the part most likely to be dropped as an
optimisation: if the coarse crop spread is worse than 3 coarse pixels,
the two-resolution result is **discarded whole** and the original
full-resolution search is run for that frame. A crop-only recheck at the
coarse heading is not enough — it let 2 wrong-area look-alikes through
that the full search refuses, and the coarse crop test once scattered to
103 m where full resolution agrees to 2 m, losing a true answer. About
2 % of the pipeline's dev answers take that path.

**Tilt refinement, above 300 m only.** `code/geoloc/refine/`. A tilt
error moves the answer by about `h` times that error: 17 m per degree at
1000 m, against a scoring sigma of at least 8 m. Below 300 m a 0.5 deg
error is under 3 m and the 36 block searches are not worth their time.
`dense.block_matches(local_px=16)` searches each block only near the
whole-frame shift, which is safe here because a kept block has to land
there anyway — and is **forbidden** for the 5 km block-agreement check,
where a local search would hand look-alikes the agreement they are being
tested for. On a synthetic frame at 600 m the refinement recovers about a
third of a tilt-induced offset and declines to move a correctly reported
frame at all; that partial correction is the ported behaviour, not a
porting mistake, and `code/geoloc/refine/README.md` says why.

**The deadline.** 22 s per image. An answer after 30 s counts as
`no_match` and still costs the full 30 s of latency, which is the first
tie-breaker, so overrunning buys nothing. Once spent: no further heading
try, no refinement, and — the part that matters — **a crop test that
could not run counts as unsure**, never as a pass. The spread stays
infinite, the gate refuses, and the image costs 0 points rather than a
possible −20.

On SPEC section 6, which forbids using timing: the deadline is created
inside `localize_one` from `time.monotonic()` and dies with the call. It
measures this image's own work, so no other image, their order, their
number or the wall clock can reach it, and the organisers' test — would
this answer change if the other images were different, missing or
reordered — stays no. A slow machine can answer `no_match` where a fast
one answers, which is exactly what a deadline is for.

**The sigma-scaled crop limit is switched on** (`--crop-sigma 2.4`, which
`PIPELINE.md` section 5 recommends). It was ported with the 5 km gate and
nothing ever passed a sigma to it. It changes nothing on the dev set —
sigma is 8.0-8.3 m at 100-360 m, so the 20 m floor still rules — and at
2 km it stops the gate being tighter than the camera can see. A row we
cannot read a sigma from gets the flat 20 m, the stricter of the two.

**Measured here, on the development PC** (Ryzen 7 7800X3D, RTX 5060,
torch 2.8.0+cu128), median of 7 runs on the synthetic scene of
`tests/geoloc/test_locate.py`. **Not a Jetson number, and not the
organiser dev set.**

| frame | | `dev` path | 17 headings, grid | 17, c2f | this branch |
|---|---|---|---|---|---|
| 100 m (0.44 m/px) | CUDA | 226 ms | 443 | 333 | **176** |
| | CPU | 331 ms | 684 | 509 | **218** |
| 150 m (0.65 m/px) | CUDA | 204 ms | 431 | 314 | **233** |
| | CPU | 297 ms | 620 | 454 | **314** |
| 400 m (1.74 m/px) | CUDA | 180 ms | 408 | 295 | **401** |
| | CPU | 249 ms | 553 | 401 | **557** |

So: the wide set roughly doubles the work, the coarse-to-fine walk gives
back a quarter to a third of that, and the two-resolution search gives
back the rest and more — at 100 m it is faster than the five-heading
search it replaces. At 400 m the frame pixel is already coarser than
1.0 m, so there is no two-resolution saving and the tilt refinement is
running: that is the ~110 ms (CUDA) / ~155 ms (CPU) difference from the
`17, c2f` column, and it is the price of the correction above 300 m. The
position error is unchanged to a few centimetres in every row.

**Not verified:** anything on an Orin, any score on the organiser dev set
measured in this repo, and every threshold quoted above — 0.959 vs 1.000,
the 3 m coarse-crop rule, the 2 % fallback rate, the ~45 % block cost —
which are the reference pipeline's own, measured on a laptop RTX 4060
against its own code. PR 18 is where they get re-measured here.
## 2026-11-10 — the 5 km rough search, and what it reads from the prepared map

`kit/interface/metadata.schema.json` on `lat_sc`: "search center. The true
position is within 5 km of it. In the development set, it is equal to the
ground truth." The shipped fine path searches 70 m around it, which scores
well on the dev set for the second reason and would answer `no_match` for
almost every evaluation frame for the first. `code/geoloc/coarse/` is the
search that covers the whole 10 km circle.

It **produces candidates and decides nothing** — no gate, no answer, no
`no_match`. The re-centring, the fine check at each candidate and the
match / no_match call are the next PR, and the seam is `coarse_search`'s
return value. That seam is deliberate: `code/run` owns the protocol and
`geoloc.gate` owns the decision, and a candidate generator that also
decided would blur both.

Ported from `ideaforge_pipeline` `ppt/area.py`, with the speed changes of
`docs/speed_porting_notes.md` sections 9 and 11.2 and the wide headings of
section 10. What the port changed, and why, is in
`code/geoloc/coarse/README.md`; the one change with any behaviour in it is
that `scale_bands` returns its bands sorted by height rather than by
demand, which moves only which template wins an exact tie between two
float32 scores.

### The storage question the mapprep entry left open, answered

That entry said "Nothing in the shipped method reads the 0.56 m level yet
... PR 15 measures which of them earns its bytes". Two things have changed
since: the submission budget is confirmed at **512 GB**, against a whole
prepared map of ~9.8 GB, and the search now exists and can be measured.
So the question is no longer "what can we drop" — at that budget, nothing
that buys latency or accuracy should be dropped, and latency is the first
tie-breaker while storage is only the second. The question is which
products are load-bearing, so the preparation builds what serve opens.

Measured on the organisers' map (two Cartosat-3 scenes, 917 km², 0.28 m,
**no overviews**) with 20 real dev frames and the search centre pushed
3 km off the truth:

- **The rough search opens the feature map and nothing else.** Its coarse
  cell came out at 2.05–2.23 m on all 20 frames, every one inside the
  10 % tolerance that lets the stored 2 m cells be used unchanged; the
  live-map fallback never fired. When it does fall back it reads at
  1.03 m or 2.05–2.23 m, never finer, so it would never want the 0.56 m
  level for its own sake.
- **The feature map pays for itself many times over in the first
  tie-breaker.** With live features the map stage was 10.7 s of a 12.8 s
  rough search (median, desktop RTX 5060); split finer on one 10.3 km
  window, 9.8 s reading the map and 3.3 s describing it. The stored
  raster replaces all of it with a windowed read.
- **2 m cells, not 4 m.** 2 m: the true place among the 16 candidates on
  20 of 20 frames, median 2.9 m out. 4 m: 16 of 20, median 5.5 m out, and
  about twice as fast. The extra metres are harmless — the fine check
  looks ±70 m around a candidate — but losing a fifth of the frames is
  not, and 1.5 GB of a 512 GB budget buys nothing back. If the Orin
  cannot hold 30 s, 4 m is a lever to pull then, with the recall measured
  on more than 20 frames first.
- **Build the 0.56 m level anyway.** The rough search does not read it,
  but the source carries no overviews, so every decimated read decodes
  full-resolution 256 × 256 blocks and averages them in GDAL. On a real
  6 km window at the 1.03 m fine grid, warm page cache: 1.3–1.5 s from
  `/data/map` against **0.9 s** from a 0.56 m level. That 1.4–1.6× goes
  to the live-feature fallback, to `code/preprocess` itself — which reads
  the whole 917 km² at 1 m to build the feature map, and whose run time
  is the third tie-breaker — and probably to the fine checks. SPEC
  section 2 drops the page cache before `serve` starts, so a cold read
  moves a quarter of the bytes instead of all of them, and the gap should
  be wider there than this table shows.

What the fine checks at each candidate want is PR 17's measurement. They
read at the frame's own GSD, 0.45–1.8 m on the dev set, from windows of a
few hundred pixels, and `PreparedMap.coarsest_at_most` hands the finer of
those frames `/data/map` anyway, because 0.56 m is not ≤ 0.45 m.

### Memory, against SPEC section 2's 16 GB

SPEC section 2: "Memory. 16 GB, shared between the CPU and the GPU (Jetson
Orin NX)", and `/tmp` is 8 GB of that same 16, in memory. A 10 km circle at
2 m cells with nine channels is the largest thing this solution allocates,
so `coarse.window_bytes(win)` reports the bill before anything is taken.
Measured for 5100 × 5100 cells and 36 templates on a desktop RTX 5060:
0.94 GB of cells, 1.15 GB of spectra, **2.61 GB peak on the device and
2.7 GB peak RSS**, reached inside `ref_spectra`; `score_map` adds nothing
on top, which is what section 11.2's in-place conjugation and
per-template placement write are for. On the real map with live features
the peaks were 2.4–3.6 GB on the device and up to 5.3 GB RSS.

About 5 GB of one 16 GB pool, before the map handles, the DEM and `/tmp`.
It should fit; it has not been tried, and if it does not, the cheapest fix
is to upload the feature map's channels one at a time so the float32 host
copy never exists. Storage is not the lever here — memory is — and the two
should not be confused.

### Verified, and on what

Desktop RTX 5060 (8 GB, sm_120, torch 2.8.0+cu128) and a 16-thread desktop
CPU, plus the organisers' map and dev frames on the same machine.
**Nothing has run on a Jetson Orin NX**, so no timing, memory or CUDA
figure above is a Jetson number: that machine is 15 W, four active cores
and 16 GB shared. The CPU fallback exists for the case where the Orin's
GPU is not reachable from inside the container and for arm64 under QEMU,
where none is; it is correct and, for a full 10 km window, far too slow
(2.67 s for 2 templates here, against 1.70 s for 36 on the GPU). The
tests use a synthetic texture, which scores ~0.9 where a real thermal
frame over a daylight map scores 0.1–0.4, so they pin the machinery and
not the accuracy.

## 2026-11-10 — the 5 km path is wired in, and it is on by default

The rough search produced candidates and decided nothing. This entry is
about the wiring that turns them into an answer, and about the one
judgement call in it: `Localizer.area_radius_m` defaults to the SPEC's
own 5000 m, so a container with a prepared map takes the 5 km path.

### The chain, per image

```
COARSE          geoloc.coarse over the 10 km circle around (lat_sc,
                lon_sc), reading the CFOG cells code/preprocess wrote
                -> up to 16 candidate places, best first
per candidate   the DEM ground height read AT THAT CANDIDATE, a
                LocalFrame re-centred there, and the same Localizer._search
                the near path runs, with the tilt refinement off
early stop      only once one candidate is clearly right AND at least
                four have been checked
GATE            geoloc.gate.AREA -- score >= 0.10, crop spread within
                max(0.5 sigma, 4 frame px), 0.03 over the runner-up or
                0.01 when strong; when that refuses, block agreement
                over the WHOLE window among the best three
re-check        +-250 m around the winner; move to a clearly better spot,
                refuse when that spot cannot itself be answered
refine          the winner only, above 300 m, at its own winning heading
```

There is **one** fine search in `code/geoloc/locate.py`, not two. The
near path's `_search` already did the right thing around `(lat_sc,
lon_sc)`; the 5 km path gives it a different centre, a different window
for the re-check, and `refine=False` while it is only comparing
candidates. `_pass`'s window setup came out into `_windows` so the block
vote builds exactly the grids the search built, and cannot drift from
them.

### Why on by default

The near path cannot answer an evaluation frame. Its window is 70 m wide
and the schema puts the truth anywhere in a 78 km² disc, so it would
return `no_match` for almost every image and score 0 — which is safe and
worthless. Against that:

- the 5 km rule set is **stricter** than the near one on every term
  (`gate.AREA` against `gate.SHIPPED`), because 78 km² holds far more
  look-alikes than a 70 m window; the reference measured 0 wrong answers
  with it on all 500 dev frames and on an independent region;
- the three rules that exist only to stop a confident wrong answer — the
  four-check minimum, the block vote and the re-check — are all ported
  and all on;
- the path **disarms itself** when `/data/preprocess` holds no feature
  map, with one line on stderr, and the near path then runs exactly as
  before. So this changes nothing until the preparation step has run on
  the released map, and it cannot turn a working container into a
  failing one.

`area_radius_m=0` is the near path only, and is what the near tests use.

### Per-image independence (SPEC section 6)

What lives on the `Localizer` between images is the map, the DEM, the
calibration, the prepared map's manifest, the feature-map handle, the
pyramid level the rough search falls back to, and the FFT device. All of
it is map-derived or model-derived, built in `load()`, and the SPEC names
exactly that as permitted. Nothing derived from a test image survives a
call: the candidate list, the per-candidate frames, their local frames,
the block counts and the winner are locals of `_match_area` and die with
it, and `localize_one` writes nothing to `self`. The per-image deadline
is started inside the call from `time.monotonic()` and dies with it too,
so a slow neighbour cannot shorten this image's budget — it can make a
slow machine refuse where a fast one answers, which is the point of a
deadline, but it cannot make one image's answer depend on another's.
`tests/test_independence.py` now asks the question of `localize_one` on a
real prepared map as well as of `code/run`.

### The deadline covers the whole chain

`TIME_BUDGET_S` is 22 s, started once per image before the rough search.
Out of budget means: stop checking further candidates — never before the
first, so there is always something to gate — skip the block vote, skip
the re-check, skip the refinement, and leave any crop test that could not
run at an infinite spread, which the gate refuses. SPEC section 3 counts
an answer after 30 s as `no_match` and still charges the full 30 s to the
latency tie-breaker, so running over buys nothing at all; a refusal costs
0 and a wrong answer costs 20.

### Measured here, and what is still not

On the organisers' dev frames with the search centre displaced a known
distance on a deterministic bearing (never `lat_sc`, which **is** the
truth on all 500 dev rows), against the real prepared map of the real
917 km² Cartosat map, on a desktop RTX 5060:

| centre displaced | frames | scored | wrong | per image, median / max |
|---|---|---|---|---|
| 2.0 km | 8 | 8 at ≤ 1σ | 0 | 9.2 s / 17.3 s |
| 4.8 km | 10 | 10 at ≤ 1σ | 0 | 8.5 s / 9.7 s |

Eighteen frames is a smoke test, not a score. **No end-to-end accuracy
figure for this path has been measured on the organisers' dev set in this
repo** — that is PR 18's job, through `kit/harness/evaluate.py` with
`scripts/dev_eval.py`'s offset datasets. And no number above is a Jetson
number: a desktop RTX 5060 has its own 8 GB and no 15 W cap, and the Orin
has neither.

### What the port leaves out

`ppt/area.py`'s extra-candidate plug-in (there is no second candidate
generator here), its per-photo band scale (the shipped calibration gives
the height), and its lazy crop test, which keeps a whole match state
alive per candidate to save ~0.2 s each. Here every checked candidate is
crop-tested: it costs time and can only ever refuse more, which is the
direction to err in. The block vote re-runs the match at the candidate
instead of holding three match states in memory — one window at a time,
on a machine with 16 GB shared between the CPU and the GPU.

## 2026-11-10 — the rough search costs itself before it starts, and degrades to the near path

A 20-frame smoke run of the submission image under QEMU
(`--platform linux/arm64 --cpu`, which is how the graded run executes)
hit the **60 s hard timeout on every frame**. Not the 30 s late cliff —
the 60 s one, which restarts the container; and SPEC section 3 says three
failures in sequence forfeit every remaining image. That configuration
scores approximately zero.

Start-up was healthy (`READY` in 12.7–14.9 s of 600 s). The cost was the
5 km rough search. `TIME_BUDGET_S` was threaded through `_match`,
`_search`, `_pass` and `dense.match_dense`, but **`geoloc.coarse` had no
deadline at all**: the 10 km search ran to completion and the budget was
only consulted afterwards. On a GPU that search is ~1.7 s; on numpy it is
~45 s for 36 templates on a 5100 × 5100 × 9 window, and an arm64 container
under QEMU pays a further ~22× on top, because an aarch64 process cannot
load the x86-64 `libcuda.so` the container toolkit injects, so there is
never a GPU in that environment.

**Switching the 5 km path off was not the answer.** It is the only path
that can answer a frame whose truth is kilometres from (`lat_sc`,
`lon_sc`), which is every frame of the evaluation set. The same code has
to engage on an Orin with a reachable GPU and stand down under emulated
CPU, deciding for itself which it is on.

Three changes, all of them about *when* the expensive search runs, none
about what it decides. `gate.AREA`, the four-candidate minimum, the block
vote and the ±250 m re-check are untouched.

### 1. A deadline, checked where nothing is half written

`coarse_search` takes a `deadline` — a `time.monotonic()` instant, the
same convention `locate` already uses — and reads it between the map read
and the templates, between height bands, between headings, and once per
template inside `score.score_map`. Those are the only boundaries at which
no array is partly written. Abandoned during scoring, the templates that
did run still produce candidates and the search returns them; abandoned
earlier, there are none and `info["stopped"]` says so. It never raises.

One clock read per template, against a full-window transform each: the
check cannot cost anything measurable.

### 2. A projection, so the work is never started

`coarse.cost.estimate_seconds` times one small `ref_spectra` and one small
`score_map` template on whatever machine is running, and extrapolates by
`n log2 n` of the padded window area to the real window and template
count. It runs *before* the warp: `coarse.plan_window` now derives the
coarse cell and the map window from `footprint_window` alone, which
projects a few hundred ground points and allocates nothing, so the shape
of the search is known before any of it is paid for.

Measured on this repo's desktop (Ryzen 7 7800X3D, 16 threads, RTX 5060 —
**not a Jetson**) against a real 5120 × 5120 × 9 window with 36 templates:

| device | probe cost | projected | actual | ratio |
|---|---|---|---|---|
| cpu, 640 px probe | 22 ms | 27.4 s | 45.5 s | 1.66× low |
| cuda, 1280 px probe | 83 ms | 3.0 s | 2.2 s | 1.35× high |

`SAFETY = 1.7` turns those into 47 s projected on the CPU and 5.1 s on the
GPU. The projection only has to land on the right side of the budget, and
the real gap is 4× on one side and 2× on the other, so being out by half
is survivable. Erring high is the safe direction: a skipped rough search
degrades, an overrun costs the container. A probe that raises counts as a
skip — it uses the same scipy or torch FFT the search does, so a probe
that cannot run is no evidence that the search could.

### 3. A reserve, and a fallback that always answers

`AREA_COARSE_SHARE` is **0.5**: the rough search may spend half of what is
left of the 22 s, 11 s, and no more. The other half is not optional. An
image needs either the fine checks that follow the rough search, or — when
the rough search is skipped or abandoned with nothing — a whole near-path
search, and the near path is the one that must never be starved, because
it is what guarantees a line at all. 11 s against ~2.2 s for a real 10 km
window on the desktop RTX 5060 is a 5× margin on a machine with a GPU, and
against ~45 s of numpy it is a refusal, which is the correct outcome.

So `_match_area` now ends `if info["stopped"] and not cands` by running
`_match_near` with the budget that remains, and labels the reason
`near(projection)` or `near(deadline)` in `serve.stderr.log`. An early
near-path answer beats a late nothing: SPEC section 3 charges silence
twice, once as the full 30 s against the latency tie-breaker and once as a
container restart that counts toward the three-in-a-row forfeit.

### Per-image independence (SPEC section 6)

The deadline is one instant, created in `_match` for one image and dead
when the call returns. The probe is measured fresh inside each call and
cached nowhere, so no timing from one image reaches another. As with
`TIME_BUDGET_S` itself, this can make a slow machine skip where a fast one
engages — which is the point — but it cannot make one image's answer
depend on another's. `tests/test_independence.py` and
`test_coarse.py::test_the_budget_carries_nothing_from_one_image_to_the_next`
ask the question.

### Measured, and not

The 20-frame QEMU smoke run is in the PR. Everything else above is a
desktop x86 measurement: **no part of this has run on a Jetson Orin**, and
the whole point of the probe is that it does not have to have been. What
is *not* verified is the engage side on real hardware — on this repo's
machines the only container that can reach a GPU is the x86 twin, which is
not a submission image, so the projection has never been observed saying
"yes" inside the arm64 container it will have to say it in.

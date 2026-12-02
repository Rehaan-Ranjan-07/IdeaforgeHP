# CLAUDE.md

Guidance for Claude Code in this repository. Sources of truth, in order: the **ideaForge End-Term Submission Guidelines** (PDF), the organiser clarifications of 30 Nov 2026 ("End-term rules: clarifications for all teams" and the End-term FAQ, which replace earlier answers in team threads), and the kit interface document `interface/SPEC.md`, which is the contract for how the solution is run. If anything here or in the repo disagrees with them, they win. The updated kit (interface document, freeze tool, evaluation harness, x86_64 base image) and the GPU-server specs are due by **4 Dec 2026**; re-check this file when they arrive.

The organisers' kit code that the setup needs is vendored unmodified under `organiser_kit/` (harness, freeze tool, interface document, base-image tooling; `organiser_kit/README_REPO.md` says what is in it). This replaces the old rule never to commit the kit: a fresh Jetson must get from `git clone` to a harness run from the repo alone. `tests/test_organiser_kit.py` pins the sha256 of every vendored file, so do not edit them; when ideaForge publishes the updated kit (due 4 Dec 2026), replace the folder wholesale and update the pins. The base image tar, built images, build caches, exported tars, the assets (weights, maps, datasets) and the frozen images stay out of git. From `frozen/` only the generated hashes are committed (see "Freeze record" below). Do not name the folder `kit/` (the guideline check forbids a tracked `kit/`). The kit's starter files were adapted into our own folders (for example `docker/jetson/`), and `scripts/kit.sh` wraps its tools.

Team code: **5624**. Today's end-term work targets the UAV Visual Geo-Localisation Challenge.

## Workflow

- Two long-lived branches, both only changed through PRs:
  - `jetson` is the default and primary branch: shared pipeline code (`code/`), preprocessing, and the Jetson image.
  - `gpu` is branched from `jetson` and adds the GPU-server image (and the optional `x86/` package). It is kept up to date by PRs from `jetson` into `gpu` (jetson flows into gpu, never the other way), so it contains both images and is the complete submission.
- Never commit or push directly to `jetson` or `gpu`. GitHub cannot enforce this (branch protection needs a paid plan), so it is a rule we follow ourselves. Every feature and update goes through a feature branch and a PR: feature PRs target `jetson`; GPU-only work targets `gpu`.
- Merged PR branches are deleted automatically (repo setting) and must not linger. There is no `main` branch.
- Check that CI passes before merging. CI runs on PRs into `jetson` and `gpu`, and again on every push to them. A push-time `from-pr` job fails (flags the commit) if the commit is not part of any PR, which is how direct pushes are caught.
- Do not add Claude attribution lines to commits or PRs.
- Jetson-only dev ends when the real hardware is available. Real timing and memory tests happen on a Jetson Orin NX.

## What is graded

Final = 80% of the problem score: **60% blind dataset score** (Jetson run) + **20% final presentation** (which includes the report). The blind set is UAV images (thermal LWIR) not seen by the team. The reference region (~100 km x 100 km) is released 24-36 h before the submission deadline (counted from the deadline, not from the presentation); all deliverables are due at the deadline. Exact dates come from ideaForge (Discord or reviews; their decision is final).

ideaForge runs our `code/preprocess` on the GPU evaluation server, then evaluates on two platforms:
- **Jetson Orin NX 16 GB, 15 W mode**: timed run, produces the final score. Only this run's accuracy counts. The 30 s limit applies here.
- **GPU server (x86_64 + NVIDIA GPU)**: specs and time limits are published by **4 Dec 2026**. It must use the same setup as the Jetson run. ideaForge compares the two platforms, and an attempt to improve accuracy only on the GPU run is penalised unless we can justify it.

Both run **fully offline** and return "no match" when not confident.

## Interface (kit `interface/SPEC.md`)

- Containers get `--network none --read-only`, `/tmp` of 8 GB (in memory, executable, shared with the 16 GB), `HOME=/tmp`, `--shm-size=2g`. The page cache is dropped before `serve`.
- Folders in the container: `/data/map` (organiser map, read-only, also during `serve`; it does not count toward storage), `/data/dataset` (during `serve` only, read-only, **the current image only**), `/data/code` (ours, read-only), `/data/models` (ours, read-only), `/data/preprocess` (writable during `preprocess`, read-only during `serve`).
- Entry point: executable `/data/code/run`, started as `run serve`. It loads everything, then prints `READY` on stdout. Start-up is **not timed** but must finish within **10 minutes**, on both platforms.
- stdin: the CSV header first (the metadata columns without ground truth; `filename` first), then one metadata row per image. Parse with a CSV parser, not a comma split. The image is at `/data/dataset/images/<filename>`.
- stdout: exactly one line per row, flushed: `RESULT,<filename>,match,<lat>,<lon>,<confidence>` or `RESULT,<filename>,no_match,,,`. `lat`/`lon` are the **UAV position** (WGS84, degrees), not the image centre. Confidence is optional and not scored. Other stdout lines are ignored. Logs go to stderr.
- Time per image: **30 s**, from the row being sent to the `RESULT` line arriving. 30-60 s counts as no match; no answer within 60 s, or a crash, counts as no match and restarts the container; three failures in a row make all remaining images no match. Latency (first tie-breaker) is the sum over all images; a missing answer counts as 30 s.
- Images are 16-bit grayscale PNG, 320x256, raw (lens distortion not removed). Each row carries its own intrinsics and distortion: use them (same camera model, FLIR Boson 320 uncooled, but the drone and unit can differ). Use the supplied intrinsics, distortion and nominal mount as given; ideaForge will answer further boresight questions. The row also has `lat_sc`/`lon_sc`: the true position is within 5 km of them (in the development set they equal the ground truth; in the evaluation set they do not).
- On exit of stdin, exit.

### Preprocessing (`code/preprocess`)
- Optional executable `code/preprocess`, no arguments. ideaForge runs it **offline on the GPU server**, in our GPU image or a separate x86_64 image. We do not hand over a `preprocess/` folder; both containers load the output of that run.
- It reads `/data/map`, `/data/code`, `/data/models`, writes `/data/preprocess`, and writes a log to `/data/preprocess/preprocess.log`. Fully automatic; training or fine-tuning on the map is allowed.
- No fixed time limit, but preprocessing wall-clock is the third tie-breaker. Its README gives expected runtime, resource needs and output size.
- Public data (DEM, Sentinel-2, OpenStreetMap) must be downloaded by us before the deadline, cropped to the released region and included in the submission with the model files. It is declared in the report and counts toward storage.

## Deliverables

What we submit (the kit's `tools/freeze.py` produces `frozen/`; the `frozen/` folder keeps the mid-term layout with one more image for the GPU server; the exact layout comes with the updated kit):

| Item | Contents |
|---|---|
| `code/` | Executable `run`, optional `preprocess`, shared pipeline code. One copy for both platforms, with platform switches in code. |
| `models/` | Weights and other large files. Prebuilt TensorRT engines for the Orin NX (L4T R36.4, TensorRT 10.3) are allowed at our own risk; always keep a fallback that builds them into `/tmp` during start-up. |
| Jetson image | Built `FROM` the published Jetson base image (`uav-geoloc-base:jp6-arm64`). Environment only (libraries); code and models are mounted at run time. |
| GPU-server image | Built `FROM` the published x86_64 twin of the base (published with the specs). |
| Preprocessing image | Only if preprocessing needs a different x86_64 image than the GPU-server image. |
| `x86/` + `PLATFORM_DIFFERENCES.md` | Only if the GPU server needs different files (for example a PyTorch checkpoint where the Jetson uses a TensorRT engine). List every difference and why. |
| Report | `report/5624_endterm_report.pdf`. Main text about 10 pages; title page, table of contents, references and appendices do not count. |
| Slides | `presentation/5624_endterm_presentation.pdf`, submitted at the deadline with everything else. |

`evidence/` is not needed. The submission is assembled later; do not scaffold placeholder deliverables in the repo unless asked. Extra files carry no penalty. ideaForge builds and runs everything from our READMEs without our help, so READMEs must be complete.

### Both platforms
- Same method: same models, weights, thresholds and decision logic, same input handling and output. Only platform-required differences (CUDA/TensorRT versions, engine builds) are allowed and are documented.
- Keep shared pipeline code in one place so the two images cannot drift.
- Keep the image and `/data` contents essential: no `.claude/`, `.github/`, `tests/`, `evidence/` or `kit/`.
- Engines are never committed to git.

## Scoring

Error = WGS84 geodesic distance (m) between predicted and true position, compared with `sigma = sqrt(8^2 + (3*GSD)^2)`, where `GSD = h/f` (`h` altitude above take-off, minimum 100 m; `f` focal length in pixels from the supplied intrinsics).

| Error | Points |
|---|---|
| up to 1 sigma | +10 |
| 1-2 sigma | +6 |
| 2-4 sigma | +3 |
| 4-8 sigma | 0 |
| over 8 sigma | -20 |
| no match | 0 |

`accuracy score = total points / (10 x number of test images)`; negative counts as 0; `final dataset score = 60 x accuracy score`. A wrong answer costs twice what a perfect one earns, so a reliable reject step matters. Boundary errors take the better range.

Ties (differences within statistical uncertainty, judged by a statistical test on the per-image points) are broken in order by: (1) lower Jetson blind-run latency, (2) lower storage = uncompressed layers our image adds to the base + `code/` + `models/` + `preprocess/` output + bundled public data, (3) lower preprocessing wall-clock on the GPU server.

## Rules of engagement

Solutions must be automatic, self-contained and reproducible on the target hardware. ideaForge may inspect code and logs and re-run anything (including a random subset of images, one container per image, in a different order, comparing the answers). A violation means disqualification.

Allowed:
- Any method or model, including pretrained models and datasets whose licence permits non-commercial research use, declared in the report.
- Synthetic training data (EO-to-thermal translation, views generated from the supplied satellite reference).
- Public datasets (elevation models, Sentinel-2, OpenStreetMap) if declared, their terms allow it, and they are bundled (no downloads at run time).
- Training or adapting models on the released region inside the automatic preprocessing step.
- Training on the development frames, tuning thresholds on them and fitting constants from them, declared in the report. Constants stay fixed during the evaluation run. Boresight offsets may be estimated from development data (or the method made robust to them), never from test images.
- Keeping map data in memory between images (loaded indexes, cached map tiles, a warm GPU).
- Bringing our own Jetson Orin (or similar edge hardware) to test during the evaluation window; ideaForge runs preprocessing on its own GPU server, so we need no large compute.

Not allowed:
- Network access during preprocessing or evaluation.
- Manual annotation or labelling of the reference region, or manual edits to the preprocessing output.
- Reverse-engineering ground truth from file names, ordering, timestamps or timing.
- **Answering an image with anything but that image's own inputs.** An answer may use only the image, its metadata row, the map, our code, models and preprocessing output. No tracking, filtering, "stay near the last answer", mosaics or indexes built from test images, matches between test images, adaptation or normalisation with statistics from more than one test image. Test: if the other test images were different, missing or in another order, the answer must not change.
- Using earlier answers or confidences to adapt later answers, or making more than one pass over the images. Each image is shown once and there is no feedback on answers during the run.
- Using reference or training imagery of the evaluation region other than what ideaForge supplies and declared public datasets.

Data handling: supplied imagery is for this competition only, must not be redistributed (never commit maps, datasets or ground truth) and must be deleted afterwards. Derived indexes and model weights may be kept.

## Code layout and pipelines

Two pipelines by altitude and two preprocessing stages, one shared `code/` tree. Altitude is the metadata column `alt` (UAV altitude above the take-off point, metres); the split value is one constant (`ALT_SPLIT_M = 1000`).

```
code/
  run                   serve protocol + altitude dispatch only (no method code)
  preprocess            map preprocessing driver (/data/map -> /data/preprocess)
  common/               config (paths, budgets), io, camera, serve_support
  uav_prep/             UAV-image preprocessing (thermal cleanup, nadir/orthorectify, north-up query)
  map_prep/             map preprocessing (low-alt: pyramid, tile banks, whitening; high-alt: hashed map copies)
  retrieval/            embedders shared by map_prep and the pipelines (SAMF, Config A, whitening)
  pipelines/low_alt/    alt < 1000 m: retrieval + CFOG rerank + MINIMA-ELoFTR + frozen answer rule (built first)
  pipelines/low_alt_blocks/  optional alt < 1000 m alternative, off by default (common.config.LOW_ALT_PIPELINE): SAMF-D1 + Config A
                        retrieval, CFOG check of 50 places, block-evidence rule; its own vendored code in samf_cfog/ (see its README)
  pipelines/high_alt/   alt >= 1000 m: sobel3 / tile-consensus / sigma pipeline (after low_alt)
  third_party/          vendored code with VENDORED.md (licence status in docs/low_alt)
```

- A pipeline object exposes `localize_one(image_path, meta) -> Fix|None`; `run` owns the protocol, a pipeline never prints. Any failure is no_match, never a crash. A pipeline that fails to load disables only its own band.
- The high-altitude pipeline reuses the low-altitude preprocessing (thermal cleanup, MaDCoW, DEM gate, same weights); do not write that code twice.
- Serve keeps no frame cache: `GEOLOC_PREP_CACHE` must stay unset, nothing is written outside `/tmp`, nothing carries from one image to the next.
- Every frozen constant lives in the pipeline's `constants.json`; the answer rule file is frozen: every fitted value is the validated one (pinned by a content digest in the tests; only a local-path note in it was removed). Do not retune on the evaluation data.
- The code came from team bundles built as one all-altitude pipeline. Moves must be faithful: imports and paths only, no change to method logic or constants unless an issue says so.
- Licence status of vendored code, weights and datasets is tracked in `docs/low_alt/DECLARATIONS.md`. Items marked TO CONFIRM stay that way until the team closes them; never write that something is cleared.
- No personal names or team identity (member names, GitHub org or repo URLs) in code, comments, docs, commits or PRs. Keep upstream third-party licence and author notices that licences require.

## Testing on the Jetson

Test on the Orin NX 16 GB in 15 W mode (`sudo nvpmodel -m 2`). `scripts/kit.sh` wraps the vendored kit in `organiser_kit/` (`load-base`, `check-base`, `build-jetson`, `sample`, `smoke`, `eval`, `freeze`; `KIT_DIR` overrides the kit, `ASSETS` points at the assets folder). On a fresh Jetson follow `docs/JETSON_SETUP.md`; `scripts/jetson_check.sh` is the read-only readiness check. The image is built from `docker/jetson` `FROM` the published base. Per test run: every image under 30 s, peak memory within 16 GB shared, no crashes or restarts, answers independent of image order (`--shuffle`), preprocessing run through the harness `--run-preprocess` and its time and output size recorded. Weights, maps, datasets, engines and `runs/` outputs are never committed; of `frozen/` only `freeze.json` and `FREEZE_VALUE.txt` are.

## Freeze record

`scripts/kit.sh freeze` runs the kit's `tools/freeze.py` and then writes `frozen/FREEZE_VALUE.txt` (the sha256 of `frozen/freeze.json`, the freeze value). Commit those two files, and only those, through a PR: `freeze.json` holds the digests of `solution.tar` and of the image(s), the base chain ID, the storage sizes and our declarations, with no paths. `solution.tar`, `image.tar` and `preprocess_image.tar` never go into git (`.gitignore` keeps them out and `scripts/check_guidelines.py` fails if one is tracked, or if the two committed files are malformed or disagree). Anyone holding the delivered `frozen/` folder verifies it against the repo with `scripts/kit.sh freeze-check` (it reads the committed value). A rebuilt image almost always has a different digest, so a re-freeze means a new `freeze.json`, a new value and a new PR.

## Open items (check the 4 Dec kit and Discord)

GPU-server specs and time limits; the x86_64 base image; the updated freeze tool and harness; whether a DEM is supplied; boresight guidance; the Pokhran 2000-2100 m roll question.

## Repo notes

- Do not commit weights, maps, datasets, images, archives or engines (see `.gitignore`); `scripts/check_guidelines.py` and CI (`.github/workflows/guidelines.yml`) enforce the basics.
- The mid-term setup (env-only image, kit harness, evidence/) was removed; the end-term uses the kit interface again, and the kit code it needs is vendored in `organiser_kit/`.
- Checks: `python3 -m unittest discover tests` and `python3 scripts/check_guidelines.py`.

## CI tests

- `.github/workflows/tests.yml` (job `pytest`) runs `python -m pytest` on PRs and pushes for `jetson` and `gpu`. CPU only (numpy, OpenCV, scipy, pyproj, rasterio; exact pins in `requirements-ci.txt`); tests that need torch, a GPU, weights or the real map are never part of it (`@pytest.mark.gpu`, excluded by default).
- It protects the behaviour of the low-altitude code against the golden outputs in `tests/golden/` (provenance in `tests/golden/README.md`) and the `code/run serve` transcript, and of the high-altitude code against `tests/golden/highalt/` (provenance in its README; includes the whole Locator on a synthetic scene on the CPU, the 30 s guard with a fake clock and the order-independence test). A failing golden test means behaviour changed.
- Goldens change only for an intended behaviour change: `python scripts/update_golden.py --accept-behaviour-change`, then justify every changed golden file in the PR. Never regenerate to turn a red check green.
- Test modules that need numpy/pytest are named `golden_test_*.py`, because the guidelines workflow runs `unittest discover` with the stdlib only.

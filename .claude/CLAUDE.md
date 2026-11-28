# CLAUDE.md

Guidance for Claude Code in this repository. Source of truth: the **ideaForge End-Term Submission Guidelines** (PDF). If anything here or in the repo disagrees with it, the PDF wins. `kit/` is old mid-term material: gitignored, local reference only, ignore it, never commit or recreate it.

Team code: **5624**. Today's end-term work targets the UAV Visual Geo-Localisation Challenge.

## Workflow

- Two long-lived branches, both only changed through PRs:
  - `jetson` is the default and primary branch: Jetson container development, shared pipeline code and preprocessing.
  - `gpu` is branched from `jetson` and holds the GPU container. It is kept up to date by PRs from `jetson` into `gpu` (jetson flows into gpu, never the other way), so it contains both containers and is the complete submission.
- Never commit or push directly to `jetson` or `gpu`. GitHub cannot enforce this (branch protection needs a paid plan), so it is a rule we follow ourselves. Every feature and update goes through a feature branch and a PR: feature PRs target `jetson`; GPU-only work targets `gpu`.
- Merged PR branches are deleted automatically (repo setting) and must not linger. There is no `main` branch any more.
- Check that CI passes before merging. CI runs on PRs into `jetson` and `gpu`, and again on every push to them. A push-time `from-pr` job fails (flags the commit) if the commit is not part of any PR, which is how direct pushes are caught.
- Do not add Claude attribution lines to commits or PRs.
- Jetson-only dev ends when the real hardware is available. Real timing and memory tests happen on a Jetson Orin NX.

## What is graded

Final = 80% of the problem score: **60% blind dataset score** (Jetson run) + **20% final presentation**. The blind set is UAV images (thermal LWIR) not seen by the team. The reference region (~100 km x 100 km) is released 24-36 h before the deadline; all deliverables are due at the deadline. Exact dates come from ideaForge (Discord or reviews; their decision is final).

ideaForge runs our preprocessing pipeline on the GPU evaluation server, then evaluates on two platforms:
- **Jetson Orin NX 16 GB, 15 W mode**: timed run, produces the final score.
- **GPU server (x86_64 + NVIDIA GPU)**: accuracy only, not timed. Exact specs are shared by **4 Dec 2026**.

Both must run **fully offline** (no downloads at run time) and return "no match" when not confident.

## Deliverables (final layout: use exactly)

This repo is for development only. The submission is assembled later by adding the finished containers directly in this layout; do not scaffold these folders or placeholder deliverables in the repo unless asked.

| Path | Contents |
|---|---|
| `container_jetson/` | Dockerfile (Jetson base image), entry-point script, source, models, build/run README |
| `container_gpu/` | Dockerfile (x86_64 standard CUDA base image), entry-point script, source, models, build/run README |
| `preprocessing/` | Automatic reference-preprocessing code, weights, config, single-command runner, README with expected runtime and resource needs |
| `report/5624_endterm_report.pdf` | Technical report, about 10 pages |
| `presentation/5624_endterm_presentation.pdf` | Final slides |

Extra files carry no penalty. ideaForge builds and runs everything from our READMEs without our help, so the READMEs must be complete.

### Containers (both)
- **Self-contained**: models, code, weights, libraries and TensorRT engines are all inside the image. Keep only what is essential: no `.claude/`, `.github/`, `tests/`, `evidence/` or `kit/`.
- Single entry point taking: preprocessed reference folder, input folder, output path.
- Process images **one at a time, in the listed order**. Each image is answered **within 30 s**, otherwise it counts as "no match".
- Output: one row per image with name, status, latitude, longitude (if matched) and optional confidence (not scored). A missing or malformed row counts as "no match".
- Platform-specific files (e.g. TensorRT engines) are built **inside the container from the shared artefacts, before the first image is processed**. Engines are never committed.
- The GPU container runs the **same pipeline** as Jetson: same models, weights, thresholds and decision logic, same entry-point arguments, input handling and output format. Only platform-required build or runtime differences are allowed (CUDA/TensorRT versions, engine builds). ideaForge may ask us to explain result differences. The Jetson base image cannot be used for the GPU container.
- Keep shared pipeline code in one place so the two containers cannot drift.

### Preprocessing pipeline
- Runs from a **single command**: raw reference folder in, artefacts folder out.
- Fully automatic: no manual steps, annotation or interactive input.
- Includes every model, weight and dependency it needs.
- Must fit the GPU evaluation server's specs. May train or adapt models on the region.
- Produces artefacts **both containers can load**. ideaForge runs it on the GPU server; we do not upload preprocessed artefacts.
- Writes its own logs.

### Report
Method in full detail, data and licences used (every public pretrained model and dataset), internal benchmarks on public or test data, and known limitations.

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

Ties (differences within statistical uncertainty) are broken in order by: (1) lower Jetson blind-run compute time, (2) lower SSD storage (Docker image + reference artefacts), (3) lower preprocessing wall-clock time on the GPU server.

## Rules of engagement

Solutions must be automatic, self-contained and reproducible on the target hardware. ideaForge may inspect code and logs and re-run anything. A violation means disqualification.

Allowed:
- Any method or model, including pretrained models and datasets whose licence permits non-commercial research use, declared in the report.
- Synthetic training data (EO-to-thermal translation, views generated from the supplied satellite reference).
- Public datasets (elevation models, Sentinel-2, OpenStreetMap) if declared and their terms allow it.
- Training or adapting models on the released region inside the automatic preprocessing pipeline.

Not allowed:
- Network access during preprocessing or evaluation.
- Manual annotation or labelling of the reference region.
- Reverse-engineering ground truth from file names, ordering, timestamps or similar.
- Using one test image to answer another (no tracking, filtering or cross-image statistics); each image is answered on its own.
- Using reference or training imagery of the evaluation region other than what ideaForge supplies and declared public datasets.

Data handling: supplied imagery is for this competition only, must not be redistributed (never commit maps, datasets or ground truth) and must be deleted afterwards. Derived indexes and model weights may be kept.

## Repo notes

- Do not commit weights, maps, datasets, images, archives or engines (see `.gitignore`); `scripts/check_guidelines.py` and CI (`.github/workflows/guidelines.yml`) enforce the basics.
- The mid-term setup (env-only image, `code/run serve`, kit harness, evidence/) was removed; it remains in git history if needed.
- Checks: `python3 -m unittest discover tests` and `python3 scripts/check_guidelines.py`.

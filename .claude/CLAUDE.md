# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Workflow

This is the final submission repo.

- Never commit or push directly to `main`. Every change goes through a branch and a pull request.
- Branches must not remain on GitHub after merge: delete the remote branch when its PR is merged (e.g. `gh pr merge --delete-branch`, or enable "Automatically delete head branches" in the repo settings).
- Never modify anything under `kit/`. It is provided by the company and must stay exactly as shipped. Make changes in `container/`, `scripts/`, `code/`, `models/` or the docs instead, and ask first if a task seems to need a `kit/` change.

## Build and test commands

There is no linter or unit-test suite; checks are the build and the harness smoke test. Run from the repo root.

- Load the base (once): `sha256sum uav-geoloc-base_jp6-arm64.tar.gz` (compare with `file_sha256` in `kit/base/published.json`), `docker load -i uav-geoloc-base_jp6-arm64.tar.gz`, then `python3 kit/tools/freeze.py --check-base` (must print `BASE OK`).
- x86 hosts, arm64 emulation: `docker run --privileged --rm tonistiigi/binfmt --install arm64`.
- Build the image: `scripts/build_arm64.sh [--tag TAG]` (default tag `ideaforgehp:dev`, context `container/`).
- Smoke test: `scripts/eval_pc.sh --arm64 --limit 3` (this is also the way to run a single quick check; `--limit N` caps the images).
- Validate an output file: `python3 kit/interface/validate_output.py runs/<ts>/results.csv --metadata <dataset>/metadata.csv`; score with `python3 kit/harness/score.py <results.csv> <metadata.csv>`.
- On a Jetson: `docker run --rm --runtime nvidia --entrypoint python3 <image> /opt/base/first_boot_check.py` and `/opt/starter/gpu_check.py`.

## Architecture

The image is the environment only: the published base plus pinned torch, OpenCV and `container/requirements.txt`. The harness (`kit/harness/evaluate.py`) mounts `code/` at `/data/code`, `models/` at `/data/models`, `preprocess/` at `/data/preprocess` and the map at `/data/map`, offline (`--network none`, read-only root, `/tmp` scratch), then starts `/data/code/run serve`. `code/run` is currently a placeholder to be replaced with the real `load()` / `localize_one()`. Rebuild the image only when `container/requirements.txt` changes. `kit/` is the organizers' material and `kit/base/versions.env` holds the pins; do not edit the Dockerfile ARG defaults. Contract: `kit/interface/SPEC.md`.

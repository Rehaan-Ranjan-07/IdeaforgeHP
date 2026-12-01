# IdeaforgeHP

Development repo for the ideaForge UAV Visual Geo-Localisation Challenge
(end-term, team 5624). Requirements, scoring, rules and the branch workflow
are in `.claude/CLAUDE.md`. The run interface is the organisers' kit
`organiser_kit/interface/SPEC.md`; the kit is vendored unmodified in
`organiser_kit/`.

## Layout

- `code/`: executable `run` (started as `run serve`) and optional `preprocess`.
  One shared copy for both platforms, with platform switches in code.
- `models/`: weights (gitignored), mounted at `/data/models`.
- `organiser_kit/`: the organisers' kit (harness, freeze tool, interface
  document, base-image tooling), vendored unmodified; replace it wholesale when
  ideaForge publishes the update (`organiser_kit/README_REPO.md`).
- `scripts/`: `kit.sh` (wrapper around the kit), `jetson_check.sh` (read-only
  readiness check), `check_guidelines.py`.
- `docs/JETSON_SETUP.md`: fresh Jetson, step by step, from `git clone` to a
  harness run; `docs/jetson/` holds the assets layout and manifest.
- Jetson image: built `FROM` the published Jetson base image.
- GPU-server image (and an optional `x86/` package with
  `PLATFORM_DIFFERENCES.md`): built `FROM` the published x86_64 twin.
- The submission (`frozen/`, report, slides) is assembled later and is not
  committed. Of `frozen/` only the generated hashes (`freeze.json`,
  `FREEZE_VALUE.txt`) are committed, so others can verify a delivered
  folder; the images never are.

## Branches

- `jetson` (default): shared pipeline code, preprocessing and the Jetson image.
- `gpu`: branched from `jetson`; adds the GPU-server image. Kept up to date by
  PRs from `jetson` into `gpu`.

Both branches change only through pull requests. Checks:

```
python3 -m unittest discover tests
python3 scripts/check_guidelines.py
```

## Regression tests (pytest)

`.github/workflows/tests.yml` (job `pytest`) runs `python -m pytest` on every PR
into `jetson` and `gpu`. The suite is CPU only (numpy and OpenCV, see
`requirements-ci.txt`) and protects the **behaviour** of the low-altitude code: the
answer rule, the multi-crop vote, CFOG, camera/scoring geometry, protocol parsing,
whitening, map tile geometry and the serve protocol. It compares the code with
golden outputs produced from the original bundle code (`tests/golden/README.md`).
It does not run anything that needs torch, a GPU, weights or the map.

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-ci.txt
python -m pytest
```

Goldens change only for an intended behaviour change: run
`python scripts/update_golden.py --accept-behaviour-change` and justify every
changed golden file in the PR.

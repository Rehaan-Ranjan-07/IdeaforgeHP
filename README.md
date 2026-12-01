# IdeaforgeHP

Development repo for the ideaForge UAV Visual Geo-Localisation Challenge
(end-term, team 5624). Requirements, scoring, rules and the branch workflow
are in `.claude/CLAUDE.md`. The run interface is the organisers' kit
`interface/SPEC.md` (kit files are not tracked here).

## Layout

- `code/`: executable `run` (started as `run serve`) and optional `preprocess`.
  One shared copy for both platforms, with platform switches in code.
- `models/`: weights (gitignored), mounted at `/data/models`.
- Jetson image: built `FROM` the published Jetson base image.
- GPU-server image (and an optional `x86/` package with
  `PLATFORM_DIFFERENCES.md`): built `FROM` the published x86_64 twin.
- The submission (`frozen/`, report, slides) is assembled later and is not
  committed.

## Branches

- `jetson` (default): shared pipeline code, preprocessing and the Jetson image.
- `gpu`: branched from `jetson`; adds the GPU-server image. Kept up to date by
  PRs from `jetson` into `gpu`.

Both branches change only through pull requests. Checks:

```
python3 -m unittest discover tests
python3 scripts/check_guidelines.py
```

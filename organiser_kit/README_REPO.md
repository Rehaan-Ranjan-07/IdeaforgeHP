# organiser_kit/ (vendored)

This folder is a copy of the organisers' kit, committed unmodified so that a
fresh checkout has the harness, the freeze tool, the interface document and
the base-image tooling it needs. Do not edit the files here;
`tests/test_organiser_kit.py` pins the sha256 of every one of them.

Exported from (the contents of `EXPORTED_FROM`):

    c0ad0c5b74420e425f8215b08a3079a1ed00f9f5

Included: `interface/` (SPEC.md, metadata.schema.json, validate_output.py),
`harness/` (evaluate.py, score.py, make_sample_data.py), `tools/freeze.py`,
`base/` (published.json, versions.env, build.sh, first_boot_check.py,
BUILD_WITHOUT_JETSON.md, Dockerfile.jp6-base, Dockerfile.x86-twin), `docs/`
(platform.md, how_it_works.md), README.md and the kit's own `.gitattributes`
and `.gitignore`. The kit's `starter/` and `examples/` are not vendored: the
starter was adapted into `docker/jetson/`.

## This is a DRAFT kit

ideaForge publishes an updated kit (interface document, freeze tool,
evaluation harness, x86_64 base image) by 4 Dec 2026. When it arrives, replace
this folder wholesale (delete the old files, copy the new ones, keep this
file) and update the hashes in `tests/test_organiser_kit.py`
(`cd organiser_kit && find . -type f | sort | xargs sha256sum`). Then re-read
`scripts/kit.sh` and `docs/JETSON_SETUP.md` against the new tools.

## Never committed

The base image tar (`uav-geoloc-base_jp6-arm64.tar.gz`), exported image tars,
built images, `base/.buildx-cache/`, assets and `frozen/` stay out of git
(`.gitignore`). The base image is supplied by hand and checked against
`base/published.json` (`scripts/kit.sh load-base`).

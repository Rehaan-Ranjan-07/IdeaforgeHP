# Golden files

Pinned outputs of the low-altitude code for fixed, seeded inputs. `tests/golden_test_behaviour.py` runs the same inputs through the code in
this repository and compares: exact for integers, strings and booleans, `numpy.isclose` (rtol 1e-5, atol 1e-6) for floats.

The inputs and the functions that are run live in `tests/goldenlib.py` (`case_*` functions, all seeded with `numpy.random.default_rng`).
CPU only: numpy and OpenCV, nothing that needs torch, rasterio, weights or a map.

## Provenance

`rule.json`, `multicrop.json`, `cfog.json`, `camera.json`, `io.json`, `whiten.json`, `serve_support.json`, `tiles.json`, `uav.json` and
`locate.json` were produced from the ORIGINAL bundle code (the code before it was moved into this repository's layout), not from this
repository: `tests/goldenlib.py` was run against the original modules under `python -I` with Python 3.10, numpy 1.26.4 and
opencv-python-headless 4.10.0.84. Running `scripts/update_golden.py` on the moved code afterwards rewrote byte-identical files, which is
the evidence that the move did not change behaviour.

| golden | original file (sha256) |
|---|---|
| rule.json | geoloc/rule.py `491612c3801b31f0213e9552ebe3fdf80ffdc6dcb3e6657dd35b08817e0267b6`, rule/frozen_R2na_x3.json (original file sha256 `956569d10a9d35278df5b9881d7acd113fbccd017c47c29dccc23079b3fd268d`; the repo copy differs only in a removed local-path note, sha256 `9f62d754c2b2747c3ceaa0a300a2d46b2e9aa45d75f586a176266375bc0df886`, all fitted values identical) |
| multicrop.json | geoloc/multicrop.py `ab4e15491608853ab0bff00944df2380e2832f00c1fcf2ba2af52cbef7a18c96` |
| cfog.json | geoloc/cfog.py `cdbc661dcaf751d9da740d04edbd0e421959c41e8deced80f1e72ec8c421e88f` |
| camera.json | geoloc/camera.py `e1e6e828a076baeea267b7937a494c30ce4d10f6bfd9cd91759b62b05a5a63fe` |
| io.json | geoloc/io.py `d98f8271d2ba978aef047043002766261f0cd99c9955449274cbc003dde9252d` |
| whiten.json | geoloc/whiten.py `33f894921556fac72ff353bc28fd0e896337d96eae53b5248a51e497fbb7db04` |
| serve_support.json | geoloc/serve_support.py `a5c08e10b671b06bc6aaee79f4b17866432380ae2807ed4e49c5ed51bc147f2e` |
| tiles.json | geoloc/sat_tiles.py `f180002c92ca12d34cd6b9caf449f3b366580b42951d763fb0c7f390d0e73cd1`, mapprep/q02_tiles.py `b111e518c386625c6257cc85c21fb2221254be27a9a2ceb1b3e6d17555dde333`, mapprep/common.py `552869103f49a6d3d7f57aec42e88c8f668b2523592aad5fe46c176446f4b197` |
| uav.json | geoloc/uav_query.py `fa6a92bfdb1de9087aa0c7de61623f5c2cb9683e6be4c4333a48b288d63e0c7a`, geoloc/prep_v2.py `471864dbdfebb556ad9b079f497da13b4265df98f194b2b21c1100e5431343cc` |
| locate.json | geoloc/locate.py `e95ae30edfa2bdbf9540381500a9dd6cfa186656caedbe5e36451bf393fe9499` |

Seeds: see each `case_*` function (11, 5, 3, 21, 8, 31, 41, 51, ...). Modules that cannot be imported on a CPU-only machine
(`map_prep/q02_tiles.py`, `map_prep/paths.py`, `uav_prep/prep_v2.py`) are tested through their pure functions, which `goldenlib.extract`
compiles from the source by AST.

Whitening: eigenvector signs depend on the LAPACK build, so the golden holds sign-free quantities (mean, column norms, Gram matrix).
Similarity fit: RANSAC on noise-free correspondences with a few outliers, rounded to 3 decimals.

## serve_protocol.txt

Transcript (stdout, stderr, exit code) of `code/run serve` driven through its `loaded=`/`stdin=` test hook with stub pipelines, for a fixed
header and rows (quoted comma in a file name, alt 499.9 / 500 / missing / NaN, unparsable and short rows, a blank file name, a pipeline that
raises). The altitude dispatch did not exist in the original bundle, so this one was generated from the code in this repository
(reviewed by hand against `code/run`), not from the original.

## Changing them

Only for an intended behaviour change: `python scripts/update_golden.py --accept-behaviour-change` (it also rewrites `tests/golden/highalt/`, see its README), review the diff, and justify each
changed file in the PR. Total size must stay under 2 MB (checked by the tests).

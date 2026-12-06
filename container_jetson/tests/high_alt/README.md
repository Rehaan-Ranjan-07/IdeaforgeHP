# high_alt tests

Version 7.0.0 (2026-12-04)

Tests of the high-altitude pipeline (`code/high_alt/`, 7.0.0), ported from `code_v7_fast/code/tests/` (81 tests passed
there on Python 3.11 / numpy 2.4.6 / OpenCV 5.0.0.93 / torch 2.14.1). They live outside `code/`, so they are not part of
the submission. `conftest.py` puts `<container_jetson>/code` on `sys.path` (so `import high_alt` and
`import altitude_router` work) and this folder (for `_synth.py`, the synthetic frames), and switches off bytecode
writing so a run never writes into `code/`. Tests write only into pytest's `tmp_path`; the Restormer weights are read
from `<container_jetson>/models/high_alt/weights`.

Target stack: Python 3.10, numpy 1.26.4, OpenCV 4.10.0.84, torch 2.8.0, scipy 1.15.3, rasterio 1.4.4, pyproj 3.7.1,
pytest 8.4.2.

## Run locally (Python 3.10 environment with the target versions)

```sh
cd <container_jetson>/tests/high_alt
python -m pytest -q
```

Without CUDA, 6 GPU tests skip (`needs CUDA`); `test_reject.py::test_evaluate_youden_and_auc` always skips
(`scripts/evaluate.py` is not ported). A full CPU run takes about 2 minutes on a laptop.
Optional: `-o cache_dir=/tmp/pytest_cache --basetemp=/tmp/high_alt_tests` keeps everything out of the repository.

## Run inside the Jetson image (later)

In a throwaway container (pytest is not part of the image): `pip install pytest==8.4.2`, then
`python3 -m pytest -q`, both in the same `--rm` container, with the GPU so the CUDA tests run too:

```sh
docker run --rm --runtime nvidia -v <container_jetson>:/w -w /w/tests/high_alt team5624-jetson:7.0.0 \
    sh -c 'pip install pytest==8.4.2 && python3 -m pytest -q -o cache_dir=/tmp/pytest_cache --basetemp=/tmp/high_alt_tests'
```

## Files

| file | tests |
|---|---|
| `conftest.py`, `_synth.py` | paths; synthetic texture, terrain and UAV-frame renderer |
| `test_area.py` | whole-area search, map window reads, re-check, rank-1 winner (4 need CUDA) |
| `test_bands.py` | visible-band choice of multi-band maps |
| `test_cache_fallback.py`, `test_hscale.py` | Locator on a synthetic GeoTIFF: template cache, candidate fallback, height-scaled windows |
| `test_coarse_temp.py`, `test_height.py` | barometric height bands and height factor |
| `test_dense.py` | coarse-to-fine turn/scale search, CFOG edge kernel (2 need CUDA) |
| `test_geometry.py`, `test_refine.py` | mounting / attitude axes, camera model, flattening, scoring, pose refinement |
| `test_map_cache.py`, `test_map_reader.py`, `test_prepare_map.py` | hashed map cache, map reader, base copy (`map_prep.prepare.base_copy`) |
| `test_map_names.py` | artefact names: same-named map files in different sub-folders (`<scene>/BAND.tif`), flat-folder names unchanged |
| `test_preprocess.py` | pre-processing steps, DEM gate, Restormer + MaDCoW on a synthetic frame |
| `test_reject.py`, `test_robustness.py` | refusal rules, tile vote, error path of `runner.serve.localize_one` |
| `test_coarse_feat.py` | new in 7.2.0: precomputed coarse features (build, window vs on-the-fly, orientation, coarse search, prepare -> Locator) |
| `test_no_clahe.py` | 11.0.0 (was `test_clahe.py`, 9.0.0-10.1.0): no CLAHE, no `HIGH_ALT_CONTRAST`; Wallis with MaDCoW; step order madcow_first at any altitude, restormer_first on request |
| `test_confidence.py` | new in 8.1.0: `runner/confidence.py` (final_highalt v2's tests; the pandas one skips without pandas) and serve's `confidence` switch (off by default, `HIGH_ALT_CONF`) |
| `test_port_additions.py` | new in 7.0.0: `altitude_router.route`, `serve.meta_from_strings`, `image_proc.cv_compat.remap`, `prepare.load_manifest` version check |

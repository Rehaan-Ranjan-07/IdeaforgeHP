# low_alt tests

New in low_alt 1.2.0. `conftest.py` puts `<container_jetson>/code` on `sys.path` and borrows `tests/high_alt/_synth.py`
for the synthetic texture. CPU only, no model weights needed (~15 s).

    cd <container_jetson>/tests/low_alt && python -m pytest -q

| file | tests |
|---|---|
| `test_ladder.py` | map ladder: levels and snapping, crop = `compose_box`, Reranker off / grey / cfog, `Localizer._ladder` / `_preload`, `preprocess._ladder` |
| `test_f2.py` | 2.0.0 (F''): settings / legacy switch, reach NMS, X4 BIC (vs the source's numbers), inlier pairs, MaDCoW shim, `GEOLOC_PREP_FINAL` checks, manifest check; 4.0.0: no CLAHE in final_prep, fixed Restormer-first order, `GEOLOC_PREP_FINAL_FRAME` = plain only, `confidence.py` = source, `x3_conf_places` vs the source's lines, `answer_confidence` vs `f2_combine.py` |

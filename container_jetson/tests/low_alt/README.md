# low_alt tests

New in low_alt 1.2.0. `conftest.py` puts `<container_jetson>/code` on `sys.path` and borrows `tests/high_alt/_synth.py`
for the synthetic texture. CPU only, no model weights needed (~15 s).

    cd <container_jetson>/tests/low_alt && python -m pytest -q

| file | tests |
|---|---|
| `test_ladder.py` | map ladder: levels and snapping, crop = `compose_box`, Reranker off / grey / cfog, `Localizer._ladder` / `_preload`, `preprocess._ladder` |

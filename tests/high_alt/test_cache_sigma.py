"""ideaforge_sobel3_tile_cache_sigma: same logic as tile_cache, sizes in PS sigma. Through Locator.locate on the synthetic
GeoTIFF scene of test_cache_fallback (no DEM: the height is the metadata altitude everywhere):
re-check +-8 sigma, precise check +-2 sigma, crop limit 3 sigma, sweep +-2 sigma per temperature, tile window +-4 sigma,
tiles 50%; the logic (precise check -> re-check -> refinement -> sweep -> re-anchor -> tile vote) is unchanged."""
import json

import numpy as np
import pytest

pytestmark = pytest.mark.gpu     # needs torch (a CUDA GPU when there is one; the CPU works, slowly)

from test_cache_fallback import _locate, _scene


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    return _scene(tmp_path_factory.mktemp("cache_sigma"))


def test_sizes_follow_sigma(scene, monkeypatch):
    from pipelines.high_alt.ppt.scoring import ps_sigma
    from pipelines.high_alt.ppt.search import area, pipeline, tiles
    from pipelines.high_alt.ppt.search.locate import height_factor
    path, img, meta = scene
    fx, alt = meta["cam_fx"], meta["alt"]
    sig = float(ps_sigma(alt, fx))
    # record every localize_dense / reference_window window size the pipeline asks for
    seen, wins = [], []
    real_ld, real_rw = pipeline.localize_dense, tiles.reference_window

    def ld(*a, **k):
        seen.append(float(k.get("search_m")))
        return real_ld(*a, **k)

    def rw(frame, est_ne, gsd, search_m, *a, **k):
        wins.append(float(search_m))
        return real_rw(frame, est_ne, gsd, search_m, *a, **k)
    import pipelines.high_alt.ppt.search.locate as L
    monkeypatch.setattr(area, "localize_dense", ld)
    monkeypatch.setattr(L, "localize_dense", ld)
    monkeypatch.setattr(tiles, "localize_dense", ld)
    monkeypatch.setattr(tiles, "reference_window", rw)
    o = _locate(path, img, meta, "all,-tile_reanchor")      # re-anchor runs its own precise check (logic kept)
    assert o["status"] == "ok", o["status"]
    assert abs(o["recheck_m"] - 8 * sig) < 1e-6 and abs(o["fine_window_m"] - 2 * sig) < 1e-6, o
    sweep = {round(2 * float(ps_sigma(alt * height_factor(T, 0.0), fx)), 6) for T in (10, 20, 30, 40, 50)}
    allowed = {round(2 * sig, 6), round(8 * sig, 6)} | sweep
    assert seen and all(round(v, 6) in allowed for v in seen), (sorted(set(seen)), allowed)
    assert round(8 * sig, 6) in {round(v, 6) for v in seen}               # the re-check ran
    assert any(round(v, 6) in sweep for v in seen)                        # the sweep ran at 2 sigma
    h_ans = o["h_answer"]
    assert wins and all(abs(w - 4 * float(ps_sigma(h_ans, fx))) < 1e-6 for w in wins), (wins, h_ans)
    assert tiles.TILE_FRAC == 0.50
    assert len(json.loads(o["tile_votes"])[0]) == 4                       # [dn, de, score, ratio]: exclude_px kept

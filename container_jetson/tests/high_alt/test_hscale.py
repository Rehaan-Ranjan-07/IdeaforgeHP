"""ideaforge_sobel3_tile_hscale: same logic as tile_cache; every window = base x max(1, h / 1600 m)
(base 60 m: precise check, refinement re-match + acceptance, height sweep, tile re-anchor; base 250 m: re-check, tile votes).
Synthetic scene of test_cache_fallback (h = 300 m, no DEM).

Ported to high_alt 7.0.0: imports only (ppt.search -> high_alt.runner, ppt.fast / ppt.scoring -> high_alt.common).
"""
import pytest

from test_cache_fallback import _locate, _scene


def test_h_scaled_formula():
    """window = base x max(1, (h / fx) / (1600 / 202.4)): grows with the photo pixel h / fx."""
    from high_alt.runner.area import FX_REF, H_SCALE_FROM, h_scaled
    assert H_SCALE_FROM == 1600.0 and FX_REF == 202.4
    # reference camera (fx 202.4): x h / 1600 from 1600 m
    assert h_scaled(60, 300, fx=202.4) == 60 and h_scaled(60, 1600, fx=202.4) == 60 and h_scaled(250, 1000, fx=202.4) == 250
    assert h_scaled(60, 2000, fx=202.4) == pytest.approx(75.0) and h_scaled(250, 2000, fx=202.4) == pytest.approx(312.5)
    assert h_scaled(60, 3000, fx=202.4) == pytest.approx(112.5) and h_scaled(250, 3000, fx=202.4) == pytest.approx(468.75)
    # long focal length (fx 500): unchanged up to h = 1600 x 500 / 202.4 = 3953 m
    assert h_scaled(60, 3000, fx=500.0) == 60 and h_scaled(250, 3000, fx=500.0) == 250
    assert h_scaled(250, 5000, fx=500.0) == pytest.approx(250 * (5000 / 500) / (1600 / 202.4))
    # short focal length (fx 100): scales from 1600 x 100 / 202.4 = 790 m
    assert h_scaled(60, 2 * 1600 * 100 / 202.4, fx=100.0) == pytest.approx(120.0)   # photo pixel = 2 x reference
    assert h_scaled(60, float("nan")) == 60 and h_scaled(60, 3000, None) == 60 and h_scaled(60, 3000) == pytest.approx(112.5)


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    return _scene(tmp_path_factory.mktemp("hscale"))


def _record(monkeypatch):
    from high_alt.runner import area, pipeline, tiles
    import high_alt.runner.locate as L
    seen, wins = [], []
    real_ld, real_rw = pipeline.localize_dense, tiles.reference_window

    def ld(*a, **k):
        seen.append(round(float(k["search_m"]), 6))
        return real_ld(*a, **k)

    def rw(frame, est_ne, gsd, search_m, *a, **k):
        wins.append(round(float(search_m), 6))
        return real_rw(frame, est_ne, gsd, search_m, *a, **k)
    for mod in (area, L, tiles):
        monkeypatch.setattr(mod, "localize_dense", ld)
    monkeypatch.setattr(tiles, "reference_window", rw)
    return seen, wins


def test_below_1600_m_windows_unchanged(scene, monkeypatch):
    seen, wins = _record(monkeypatch)
    path, img, meta = scene
    o = _locate(path, img, meta, "all,-tile_reanchor")
    assert o["status"] == "ok"
    assert set(seen) <= {60.0, 250.0} and 60.0 in seen and 250.0 in seen, sorted(set(seen))
    assert wins and set(wins) == {250.0}, wins
    assert o["recheck_m"] == 250.0 and o["fine_window_m"] == 60.0
    from high_alt.common.scoring import ps_sigma                                  # crop limit exactly 3 sigma (no 4 px floor)
    assert abs(o["crop_limit_m"] - 3 * float(ps_sigma(meta["alt"], meta["cam_fx"]))) < 1e-6, o["crop_limit_m"]


def test_windows_scale_above_threshold(scene, monkeypatch):
    """Threshold forced low for the area stage (scene: h 300 m, fx 400 -> photo pixel 0.75 m; h_scale_from 75 m ->
    reference pixel 75 / 202.4 = 0.37 m -> factor ~2): precise / refinement windows ~120 m, re-check ~500 m; the sweep and
    the tiles keep the module threshold -> 60 / 250 m here."""
    from high_alt.common import fast
    from high_alt.runner.locate import Locator
    seen, wins = _record(monkeypatch)
    path, img, meta = scene
    fast.set_flags("all,-tile_reanchor")
    try:
        loc = Locator([path], area_radius_m=500.0, topk=4, reject_rule="tile")
        loc.coarse_kw["max_px"] = 1200
        loc.fine_kw["h_scale_from"] = 75.0
        o = loc.locate(img, meta)
    finally:
        fast.set_flags("none")
    assert o["status"] == "ok"
    f = o["fine_window_m"] / 60.0
    assert 1.8 < f < 2.2, o["fine_window_m"]                       # (300 / 400) / (75 / 202.4) ~ 2.0
    assert 1.8 < o["recheck_m"] / 250.0 < 2.2, o["recheck_m"]       # same factor at the winner
    assert any(abs(v - o["fine_window_m"]) < 1e-6 for v in seen)   # the precise check used the scaled window
    assert any(abs(v - o["recheck_m"]) < 1e-6 for v in seen)        # the re-check used the scaled window
    assert 60.0 in seen and set(wins) == {250.0}                   # sweep / tiles: module threshold, unchanged

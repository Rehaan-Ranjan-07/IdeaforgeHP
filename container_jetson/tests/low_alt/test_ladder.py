"""Precomputed map ladder of the CFOG rerank (low_alt 1.2.0, ladder.py + cfog.Reranker ladder modes)."""
import numpy as np
import pytest


def _write(path, img, x0, y0, res, crs="EPSG:32643"):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", width=img.shape[1], height=img.shape[0], count=1, dtype=img.dtype,
                       crs=crs, transform=from_origin(x0, y0, res, res), nodata=0) as d:
        d.write(img, 1)


X0, Y0, RES = 300000.0, 2120000.0, 0.5


@pytest.fixture(scope="module")
def mapped(tmp_path_factory):
    """2 x 2 km scene at 0.5 m (no pyramid: windows come from the scene itself) and its ladder 1-4 m (cfog from 2 m)."""
    from _synth import make_texture
    from low_alt import ladder, serve_support as S
    d = tmp_path_factory.mktemp("lad")
    mdir = d / "map"
    mdir.mkdir()
    img = np.clip(make_texture(4000, seed=5).astype(np.float32) * 200 + 500, 1, 65535).astype(np.uint16)
    img[:300, :] = 0                                                 # a no-data strip along the top edge
    _write(mdir / "scene.tif", img, X0, Y0, RES)
    srcs = S.open_maps(S.map_files(str(mdir)), str(mdir), str(d / "pyramid"))
    const = {"oversample": 1.75, "ladder": {"min_m": 1.0, "max_m": 4.0, "cfog_min_m": 2.0, "tile": 512}}
    man = ladder.build(srcs, str(d / "ladder"), log=lambda *_: None, constants=const)
    return dict(srcs=srcs, man=man, lad=ladder.Ladder.load(str(d / "ladder"), log=lambda *_: None))


def test_levels_and_snap(mapped):
    from low_alt import ladder
    assert ladder.levels(ladder.settings({"ladder": {"min_m": 1.0, "max_m": 4.0}})) == [1.0, 1.1892, 1.4142, 1.6818,
                                                                                       2.0, 2.3784, 2.8284, 3.3636, 4.0]
    lad = mapped["lad"]
    assert lad.snap(1.25, "grey") == 1.4142 and lad.snap(1.0, "grey") == 1.0
    assert lad.snap(1.25, "cfog") is None and lad.snap(2.2, "cfog") == 2.3784
    assert lad.snap(0.8, "grey") is None and lad.snap(5.0, "grey") is None      # beyond one step / outside the ladder
    assert all(("cfog" in m) == (m["gsd"] >= 2.0) for m in mapped["man"]["levels"].values())


@pytest.mark.parametrize("g", [1.0, 2.0])
def test_crop_equals_compose_box_on_the_grid(mapped, g):
    """A window on whole grid pixels holds exactly the area means read_box composes for the same box."""
    from low_alt.cfog import compose_box, stretch_box
    lad = mapped["lad"]
    ce, cn, ww, hw = X0 + 1000.3, Y0 - 900.7, 96, 80
    win, cov, ec, nc = lad.crop(g, ce, cn, ww, hw)
    assert abs(ec - ce) <= g / 2 + 1e-9 and abs(nc - cn) <= g / 2 + 1e-9
    raw, rcov = compose_box(mapped["srcs"], ec - ww * g / 2, nc - hw * g / 2, ec + ww * g / 2, nc + hw * g / 2, ww, hw,
                            1.75)
    ref, _ = stretch_box(raw, rcov)
    assert np.array_equal(cov, rcov)
    assert np.allclose(win, ref, atol=1e-6)


def _query(srcs, e, n, side=160.0, px=256):
    from low_alt.cfog import read_box
    q, _ = read_box(srcs, e - side / 2, n - side / 2, e + side / 2, n + side / 2, px, px, oversample=1.75)
    return q


@pytest.mark.parametrize("mode", ["off", "grey", "cfog"])
def test_reranker_modes_find_the_true_centre(mapped, mode):
    """Refine-pass call (query = the tile square at T / 256, window at T / 128): every mode moves the candidate onto the
    true centre and ranks it above a wrong one; grey and cfog stay close to the original peak."""
    from low_alt.cfog import Reranker
    true_e, true_n = X0 + 1100.0, Y0 - 1200.0
    T = 200.0                                                         # T / 128 = 1.5625 m: grey 1.68 m, cfog none
    if mode == "cfog":
        T = 280.0                                                     # 2.19 m -> cfog level 2.38 m
    q = _query(mapped["srcs"], true_e, true_n, side=T)
    cands = [dict(centre_e=true_e + 0.15 * T, centre_n=true_n - 0.1 * T, tile_side=T, score=0.5),
             dict(centre_e=true_e - 600.0, centre_n=true_n + 450.0, tile_side=T, score=0.5)]
    rr = Reranker(mapped["srcs"], margin=0.25, scale=0.5, oversample=1.75, ladder=mapped["lad"], ladder_mode=mode)
    out = rr([dict(c) for c in cands], q)
    best = out[0]
    assert abs(best["centre0_e"] - cands[0]["centre_e"]) < 1e-9            # the right candidate wins
    g = T / 128 * 1.19
    err = float(np.hypot(best["centre_e"] - true_e, best["centre_n"] - true_n))
    assert err <= 1.5 * g, (mode, err, rr.stats)
    if mode != "off":
        assert rr.stats["n_ladder"] == 2 and rr.stats["src"].startswith(f"ladder-{mode}")
        base = Reranker(mapped["srcs"], margin=0.25, scale=0.5, oversample=1.75)([dict(c) for c in cands], q)[0]
        assert abs(best["peak"] - base["peak"]) < 0.1, (best["peak"], base["peak"])
    else:
        assert rr.stats["src"].startswith("read")


def test_localizer_ladder_choice_and_fallback(mapped, tmp_path, monkeypatch):
    """Localizer._ladder: off by default (speed.json), the ladder when GEOLOC_LOW_LADDER asks for it, and the original
    reads (a log line, no error) when the preprocess output has no ladder."""
    import os
    from low_alt.locate import Localizer
    pre = os.path.dirname(mapped["lad"].folder)
    monkeypatch.delenv("GEOLOC_LOW_LADDER", raising=False)
    assert Localizer._ladder({}, pre) == (None, "off")
    monkeypatch.setenv("GEOLOC_LOW_LADDER", "cfog")
    lad, mode = Localizer._ladder({}, pre)
    assert mode == "cfog" and lad is not None and lad.snap(2.2, "cfog") == 2.3784
    assert Localizer._ladder({}, str(tmp_path)) == (None, "off")


def test_preload_opens_every_reader_thread(mapped):
    """Localizer._preload: every CFOG reader thread has its own map handles before the first frame."""
    import types
    from low_alt import cfog as C
    from low_alt.locate import Localizer
    calls = []
    prep = types.SimpleNamespace(DEM_ON=False, _demblock=lambda: calls.append("dem"), _nadir=lambda: calls.append("nadir"),
                                 _tirpp=lambda: calls.append("tirpp"))
    rr = C.Reranker(mapped["srcs"], read_workers=4)
    loc = types.SimpleNamespace(prep=prep, rr=rr, C=C, srcs=mapped["srcs"])
    Localizer._preload(loc)
    assert calls == ["nadir", "tirpp"]                               # no DEM configured -> not loaded
    key = tuple(id(s) for s in mapped["srcs"])
    import threading
    seen = set()
    gate = threading.Barrier(4, timeout=30)

    def probe():
        seen.add((threading.get_ident(), key in getattr(C._tls, "cache", {})))
        gate.wait()
    for f in [rr._pool.submit(probe) for _ in range(4)]:
        f.result()
    assert len(seen) == 4 and all(ok for _, ok in seen)


def test_preprocess_builds_the_ladder_into_its_own_folder(tmp_path, monkeypatch):
    """low_alt.preprocess._ladder writes <preprocess>/low_alt/ladder/ with its manifest and returns the summary for
    map_manifest.json; a failure is not fatal (None, the run goes on)."""
    from _synth import make_texture
    from low_alt import config, ladder, preprocess, serve_support as S
    mdir = tmp_path / "map"
    mdir.mkdir()
    _write(mdir / "s.tif", np.clip(make_texture(1200, seed=2).astype(np.float32) * 200 + 500, 1, 65535).astype(np.uint16),
           X0, Y0, RES)
    pre = tmp_path / "pre" / "low_alt"
    monkeypatch.setattr(preprocess, "PRE", str(pre))
    monkeypatch.setattr(config, "MAP", str(mdir))
    monkeypatch.setattr(ladder, "speed", lambda: {"ladder": {"min_m": 1.0, "max_m": 2.0, "cfog_min_m": 2.0, "tile": 256}})
    secs, logs = {}, []
    info = preprocess._ladder(S.map_files(str(mdir)), logs.append, secs)
    assert info == dict(levels=5, bytes=info["bytes"], cfog_levels=1) and (pre / "ladder" / "manifest.json").is_file()
    assert "ladder" in secs
    monkeypatch.setattr(config, "MAP", str(tmp_path / "missing"))
    assert preprocess._ladder([str(tmp_path / "missing.tif")], logs.append, secs) is None
    assert any("WARNING" in m for m in logs)

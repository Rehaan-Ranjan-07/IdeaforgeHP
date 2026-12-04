"""tmpl_cache + cand_fallback (ideaforge_sobel3_tile_cache) on a synthetic GeoTIFF map, through Locator.locate:
- the cache gives the same answer as the uncached code (same flags otherwise) and is actually hit;
- the fallback runs ranks 2..4 when rank 1 is refused (forced here with a tile bar of 1.01) and logs every try.

Ported to high_alt 7.0.0: imports only (ppt.search -> high_alt.runner, ppt.fast -> high_alt.common.fast, ppt.photo -> high_alt.image_proc.photo).
"""
import json

import numpy as np
import pytest


def _scene(tmp_path):
    import rasterio
    from pyproj import Transformer
    from rasterio.transform import from_origin
    from high_alt.image_proc.photo.camera import Camera
    from high_alt.image_proc.photo.geometry import FixedMountAdapter
    from high_alt.runner.locate import R_BC_PS
    from _synth import TextureMap, make_texture, render_view
    tex = make_texture(2400, seed=3)                                   # 2.4 km at 1 m, origin at the centre
    path = tmp_path / "map.tif"
    x0, y0 = 300000.0, 2120000.0
    with rasterio.open(path, "w", driver="GTiff", width=tex.shape[1], height=tex.shape[0], count=1, dtype=tex.dtype,
                       crs="EPSG:32643", transform=from_origin(x0, y0, 1.0, 1.0)) as d:
        d.write(tex, 1)
    lon, lat = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True).transform(x0 + 1200.0, y0 - 1200.0)
    cam = Camera(320, 256, 400.0, 400.0, 159.5, 127.5, (0.0, 0.0, 0.0, 0.0, 0.0), "pinhole")
    att, h = (40.0, 3.0, -2.0), 300.0
    true_ne = np.array([150.0, -200.0])
    img, _ = render_view(TextureMap(tex, 1.0), cam, FixedMountAdapter(R_BC_PS).R_nc(*att), h, true_ne,
                         rng=np.random.default_rng(0))
    meta = dict(lat_sc=lat, lon_sc=lon, alt=h, yaw=att[0], pitch=att[1], roll=att[2], cam_fx=400.0, cam_fy=400.0,
                cam_cx=159.5, cam_cy=127.5, cam_k1=0.0, cam_k2=0.0, cam_k3=0.0, cam_p1=0.0, cam_p2=0.0)
    return str(path), img, meta


def _locate(path, img, meta, flags, **kw):
    from high_alt.common import fast
    from high_alt.runner.locate import Locator
    fast.set_flags(flags)
    try:
        loc = Locator([path], area_radius_m=500.0, topk=4, reject_rule="tile", **kw)
        loc.coarse_kw["max_px"] = 1200
        return loc.locate(img, meta)
    finally:
        fast.set_flags("none")


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    return _scene(tmp_path_factory.mktemp("cache"))


def test_tmpl_cache_same_answer_and_hit(scene):
    path, img, meta = scene
    a = _locate(path, img, meta, "all,-tmpl_cache")
    b = _locate(path, img, meta, "all")
    assert a["status"] == b["status"] == "ok", (a["status"], b["status"])
    assert abs(a["lat"] - b["lat"]) < 1e-7 and abs(a["lon"] - b["lon"]) < 1e-7
    assert abs(a["score"] - b["score"]) < 1e-4 and abs(a["tile_cons"] - b["tile_cons"]) < 1e-9
    assert b["turn_hits"] > 0 and b["flat_hits"] > 0, (b["turn_hits"], b["flat_hits"])
    assert b["answer_rank"] == 1 and b["n_fallback"] == 0


def test_fallback_runs_when_rank1_refused(scene):
    path, img, meta = scene
    o = _locate(path, img, meta, "all,cand_fallback", reject_thr=1.01, fallback_thr=4 / 9)
    log = json.loads(o["fallback"])
    assert o["n_fallback"] == len(log) >= 1
    assert [t["rank"] for t in log] == list(range(2, 2 + len(log)))
    assert all("result" in t for t in log)
    if o["status"] == "ok":                       # a fallback candidate passed
        assert o["answer_rank"] == log[-1]["rank"] and log[-1]["result"] == "answered"
        assert o["decided_by"] == f"fallback_rank{o['answer_rank']}"
    else:
        assert o["status"] == "refused" and o["answer_rank"] == 1


def test_fallback_quick_vote_gates_the_sweep(scene):
    """fallback_quick_vote: every fallback try gets a quick tile vote (no sweep) first; below the gate it stops there
    (no height sweep, result quick_vote_below_gate), at or above it the sweep + real vote run (tile_cons logged)."""
    path, img, meta = scene
    o = _locate(path, img, meta, "all,cand_fallback,fallback_quick_vote", reject_thr=1.01, fallback_thr=4 / 9)
    log = json.loads(o["fallback"])
    assert log and all("quick_tile_cons" in t or t["result"] in ("no_estimate", "same_place_as_refused") for t in log)
    for t in log:
        if "quick_tile_cons" not in t:
            continue
        if t["quick_tile_cons"] < 2 / 9 - 1e-9:
            assert t["result"] == "quick_vote_below_gate" and "tile_cons" not in t
        else:
            assert "tile_cons" in t and t["result"] in ("refused", "answered", "below_score_bar")

"""Precomputed coarse CFOG features (high_alt 7.2.0, map_prep/coarse_feat.py): built tile by tile over the whole map,
then cropped + warped into a frame's north-up window. Checked against the on-the-fly features of the same window."""
import numpy as np
import pytest

from high_alt.image_proc.photo.rectify import Window


def _write_map(path, img, crs, x0, y0, res):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", width=img.shape[1], height=img.shape[0], count=1, dtype=img.dtype,
                       crs=crs, transform=from_origin(x0, y0, res, res), nodata=0) as d:
        d.write(img, 1)


def _texture(n, seed):
    from _synth import make_texture
    return np.clip(make_texture(n, seed=seed).astype(np.float32) * 200 + 500, 1, 65535).astype(np.uint16)


def _centre_latlon(crs, x, y):
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
    return lat, lon


def _corr(a, b, m):
    return float(np.corrcoef(a[m].ravel(), b[m].ravel())[0, 1])


@pytest.fixture(scope="module")
def tilted_map(tmp_path_factory):
    """3 x 3 km map in a UTM zone far from its central meridian: grid north is ~6 deg off true north."""
    from high_alt.map_prep import coarse_feat
    d = tmp_path_factory.mktemp("cf")
    crs, x0, y0, res = "EPSG:32641", 1200000.0, 5000000.0, 1.0     # zone 41 (CM 63 E) at ~45 N, ~72.6 E
    p = d / "map.tif"
    _write_map(p, _texture(3000, 7), crs, x0, y0, res)
    out = d / "coarse_feat"
    man = coarse_feat.build([p], out, log=lambda *_: None, ladder=(2.0,), tile=256)
    return dict(path=p, out=out, man=man, crs=crs, centre=(x0 + 1500 * res, y0 - 1500 * res))


def test_build_manifest_and_load(tilted_map):
    from high_alt.map_prep import coarse_feat
    man = tilted_map["man"]
    assert list(man["levels"]) == ["2.0000"] and man["settings"]["edge_ksize"] == 3
    cf = coarse_feat.CoarseFeatures.load(tilted_map["out"], verify=True, log=lambda *_: None)
    assert cf.snap(1.7) == 2.0 and cf.snap(2.0) == 2.0 and cf.snap(2.01) is None
    assert cf.snap(1.6) is None                                   # more than one ladder step (+19 %) coarser


def test_window_matches_on_the_fly_features(tilted_map):
    """The precomputed window agrees with cfog_torch on sample_window of the same window, and the orientation-channel
    shift for the grid convergence makes it agree better than no shift or the opposite shift."""
    from high_alt.map_prep import coarse_feat
    from high_alt.map_prep.geo import LocalFrame, OrthoRaster
    from high_alt.runner.area import cfog_torch
    cf = coarse_feat.CoarseFeatures.load(tilted_map["out"], verify=False, log=lambda *_: None)
    lat, lon = _centre_latlon(tilted_map["crs"], *tilted_map["centre"])
    fr = LocalFrame(lat, lon, tilted_map["crs"])
    assert abs(fr.convergence_deg) > 4.0                           # the test needs a clearly rotated grid
    win = Window.centered(2.0, 900, 900)                          # 1.8 km, fully on the map
    ref, rv = OrthoRaster(tilted_map["path"]).sample_window(fr, win)
    live = cfog_torch(ref, rv)
    b = cf.bind(lat, lon)
    pre, pv = b.window(win)
    m = rv & pv
    m[:20], m[-20:], m[:, :20], m[:, -20:] = False, False, False, False
    assert m.mean() > 0.8
    c = _corr(live, pre, m)
    assert c > 0.99, c                                            # measured 0.999 (x86, CPU torch)
    # same crop without / with the opposite orientation correction: worse
    assert abs(b.last_shift) > 0.15                               # ~6 deg = ~0.3 of a 20 deg channel
    raw = pre.copy()
    worse = []
    for sgn in (-1.0, -2.0):                                     # undo the shift, or turn it the other way
        s = sgn * b.last_shift
        i0 = int(np.floor(s))
        f = s - i0
        alt = (1 - f) * np.roll(raw, -i0, -1) + f * np.roll(raw, -(i0 + 1), -1)
        worse.append(_corr(live, alt, m))
    assert all(c > w for w in worse), (c, worse)


def test_coarse_search_with_precomputed_features_finds_the_drone(tmp_path):
    """coarse_search (CPU path) on a GeoTIFF map: the precomputed features put the best coarse peak on the drone,
    like the on-the-fly features."""
    from high_alt.image_proc.photo.geometry import FixedMountAdapter
    from high_alt.map_prep import coarse_feat
    from high_alt.map_prep.geo import LocalFrame, OrthoRaster
    from high_alt.runner.area import coarse_search
    from high_alt.runner.pipeline import FLAT_CACHE, Frame
    from _synth import TextureMap, make_texture, ps_camera_guess, render_view
    tex = make_texture(2400, seed=3)
    crs, xc, yc = "EPSG:32643", 500000.0, 3000000.0              # on the central meridian: grid north = true north
    p = tmp_path / "map.tif"
    _write_map(p, np.clip(tex.astype(np.float32) * 200 + 500, 1, 65535).astype(np.uint16), crs, xc - 1200, yc + 1200,
               1.0)
    coarse_feat.build([p], tmp_path / "cf", log=lambda *_: None, tile=512)          # the default ladder
    cf = coarse_feat.CoarseFeatures.load(tmp_path / "cf", log=lambda *_: None)
    lat, lon = _centre_latlon(crs, xc, yc)
    fr = LocalFrame(lat, lon, crs)
    r = OrthoRaster(p)
    mount = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
    tm = TextureMap(tex, 1.0)
    cam, ad, h, att = ps_camera_guess(), FixedMountAdapter(mount), 300.0, (40.0, 3.0, -2.0)
    true_ne = np.array([150.0, -200.0])
    img, _ = render_view(tm, cam, ad.R_nc(*att), h, true_ne, rng=np.random.default_rng(0))
    F = Frame(img, cam, att, h, ad)
    start = true_ne + np.array([450.0, 470.0])
    out = {}
    for name, cfb in (("live", None), ("pre", cf.bind(lat, lon))):
        FLAT_CACHE.reset()
        cands, info = coarse_search(F, lambda w: r.sample_window(fr, w), start, 800.0, max_px=1000, topk=4,
                                    coarse_feat=cfb)
        out[name] = (cands, info)
    assert out["pre"][1]["coarse_src"] == "precomputed" and out["live"][1]["coarse_src"] == "on_the_fly"
    assert out["pre"][1]["coarse_gsd"] in coarse_feat.LADDER
    assert out["live"][1]["coarse_gsd"] <= out["pre"][1]["coarse_gsd"] <= out["live"][1]["coarse_gsd"] * 1.19
    for name, (cands, info) in out.items():
        err = float(np.hypot(cands[0]["ne"][0] - true_ne[0], cands[0]["ne"][1] - true_ne[1]))
        assert err < 3 * info["coarse_gsd"] + 5.0, (name, err, cands[:2])


def test_prepare_run_builds_and_serve_loads_coarse_features(tmp_path):
    """prepare.run(build_coarse=True) writes coarse_feat/ next to the map cache (its own folder under <preprocess>/high_alt/)
    and records it in the manifest (the default, build_coarse=False, writes none); load_manifest returns it; the Locator with the loaded features answers like the one without (synthetic
    scene of test_cache_fallback, start 250 m off) and reports where the coarse features came from."""
    import shutil
    from test_cache_fallback import _scene
    from high_alt.map_prep import coarse_feat, prepare
    path, img, meta = _scene(tmp_path)
    mdir = tmp_path / "map"
    mdir.mkdir()
    shutil.move(path, mdir / "map.tif")
    pre = tmp_path / "pre"
    man = prepare.run(mdir, pre, log=lambda *_: None, build_coarse=True)       # off by default since 8bffa59
    assert man["format_version"] == 3 and man["coarse_feat"]["path"] == "high_alt/coarse_feat"
    res = prepare.load_manifest(pre, mdir)
    assert res["coarse_feat"] == str((pre / "high_alt" / "coarse_feat").absolute())
    cf = coarse_feat.CoarseFeatures.load(res["coarse_feat"], log=lambda *_: None)
    no = prepare.run(mdir, tmp_path / "pre2", log=lambda *_: None)                # the default builds none
    assert no["coarse_feat"] is None and prepare.load_manifest(tmp_path / "pre2", mdir)["coarse_feat"] is None

    from high_alt.common import fast
    from high_alt.map_prep import cache
    from high_alt.runner.locate import Locator

    def run(**kw):
        fast.set_flags("all")
        try:
            loc = Locator(res["maps"], area_radius_m=500.0, topk=4, reject_rule="tile", map_cache=True, **kw)
            loc.coarse_kw["max_px"] = 600          # coarse pixel ~2 m, inside the ladder (production: >= 2 m always)
            return loc.locate(img, meta)
        finally:
            fast.set_flags("none")

    cache.set_cache_root(res["cache_root"])
    try:
        live, pc = run(), run(coarse_feat=cf)
    finally:
        cache.set_cache_root(None)
    assert live["coarse_src"] == "on_the_fly" and pc["coarse_src"] == "precomputed", (live["coarse_src"], pc["coarse_src"])
    assert live["status"] == pc["status"] == "ok", (live["status"], pc["status"])
    from high_alt.map_prep.geo import geodesic_m
    assert geodesic_m(live["lat"], live["lon"], pc["lat"], pc["lon"]) < 2.0

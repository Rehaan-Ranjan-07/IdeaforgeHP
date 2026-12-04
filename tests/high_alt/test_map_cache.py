"""Hashed map cache (ppt.maps.cache): exact k x k means, SHA-256 checks that refuse a wrong cache, and windows read from
the coarsest suitable copy match the full-resolution read. CPU only.

Ported to high_alt 7.0.0: imports only (ppt.maps -> high_alt.map_prep, ppt.photo -> high_alt.image_proc.photo); the cache root stays the v7 default (<map dir>/map_cache/).
"""
import json

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")


def _write(path, img, res=0.5, nodata=0):
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", width=img.shape[1], height=img.shape[0], count=1, dtype=img.dtype,
                       crs="EPSG:32643", transform=from_origin(300000, 2120000, res, res), nodata=nodata) as d:
        d.write(img, 1)


@pytest.fixture()
def smooth_map(tmp_path):
    import cv2
    rng = np.random.default_rng(7)
    img = cv2.GaussianBlur(rng.integers(1, 4000, (1203, 1501)).astype(np.float32), (0, 0), 5)
    img = cv2.normalize(img, None, 100, 4000, cv2.NORM_MINMAX).astype(np.uint16)
    img[:40, :] = 0                                    # a nodata strip
    p = tmp_path / "maps" / "m.tif"
    p.parent.mkdir()
    _write(p, img)
    return p, img


def test_build_writes_exact_means_and_verifies(smooth_map):
    from high_alt.map_prep import cache
    p, img = smooth_map
    man = cache.build(p, log=lambda *_: None)
    d, man_path, outs = cache.paths_for(p)
    assert man_path.is_file() and json.loads(man_path.read_text())["source"]["sha256"] == cache.sha256(p)
    with rasterio.open(outs[2]) as ds:
        x2 = ds.read(1)
        assert ds.res == (1.0, 1.0) and x2.shape == (img.shape[0] // 2, img.shape[1] // 2)
    blk = img[40:40 + 200, :400].astype(float).reshape(100, 2, 200, 2).mean(axis=(1, 3))
    assert np.abs(x2[20:120, :200].astype(float) - blk).max() <= 0.5          # rounded exact mean
    assert (x2[:20] == 0).all()                                                # nodata stays nodata
    lv = cache.verify(p, log=lambda *_: None)
    assert [round(r, 2) for r, _ in lv] == [4.0, 2.0, 1.0] and man["levels"]["8"]["factor"] == 8


def test_verify_refuses_a_changed_map_or_copy(smooth_map):
    from high_alt.map_prep import cache
    p, img = smooth_map
    cache.build(p, log=lambda *_: None)
    _, _, outs = cache.paths_for(p)
    with rasterio.open(outs[4], "r+") as ds:                                 # edit one copy
        a = ds.read(1)
        a[5, 5] += 1
        ds.write(a, 1)
    with pytest.raises(cache.CacheError):
        cache.verify(p, log=lambda *_: None)
    cache.build(p, log=lambda *_: None)
    img2 = img.copy()
    img2[600, 600] += 7                                                         # a different map, same name
    _write(p, img2)
    with pytest.raises(cache.CacheError):
        cache.verify(p, log=lambda *_: None)


def test_no_cache_is_an_error(smooth_map):
    from high_alt.map_prep import cache
    from high_alt.map_prep.geo import open_map
    with pytest.raises(cache.CacheError):
        open_map([str(smooth_map[0])], cache=True)


def test_cached_window_matches_full_read(smooth_map):
    from pyproj import Transformer
    from high_alt.map_prep import cache
    from high_alt.map_prep.geo import LocalFrame, open_map
    from high_alt.image_proc.photo.rectify import Window
    p, _ = smooth_map
    cache.build(p, log=lambda *_: None)
    full, cached = open_map([str(p)]), open_map([str(p)], cache=True)
    lon, lat = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True).transform(300375, 2119700)
    fr = LocalFrame(lat, lon, full.crs)
    for gsd, level in ((5.2, "4.00"), (2.6, "2.00"), (0.55, "0.50")):
        w = Window.centered(gsd, 100, 100)
        a, av = full.sample_window(fr, w)
        b, bv = cached.sample_window(fr, w)
        assert list(cached.level_usage()) == [level]
        m = av & bv
        assert m.mean() > 0.5
        assert np.corrcoef(a[m].astype(float), b[m].astype(float))[0, 1] > 0.98

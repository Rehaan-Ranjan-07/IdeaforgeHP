"""The map reader on the hashed map cache (the cache itself is tested in test_map_cache.py): refuses a missing cache, and a window read from the
coarsest suitable copy matches the full-resolution read. CPU only."""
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


def test_no_cache_is_an_error(smooth_map):
    from map_prep import highalt_map_cache as cache
    from pipelines.high_alt.ppt.maps.geo import open_map
    with pytest.raises(cache.CacheError):
        open_map([str(smooth_map[0])], cache=True)


def test_cached_window_matches_full_read(smooth_map):
    from pyproj import Transformer
    from map_prep import highalt_map_cache as cache
    from pipelines.high_alt.ppt.maps.geo import LocalFrame, open_map
    from pipelines.high_alt.ppt.photo.rectify import Window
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

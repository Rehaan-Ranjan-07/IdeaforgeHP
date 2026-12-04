"""The map reader uses only the full-resolution map: no pre-shrunk copies, the file's own overviews ignored.

Ported to high_alt 7.0.0: imports only (ppt.maps.geo -> high_alt.map_prep.geo).
"""
import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")


def test_file_overviews_are_ignored(tmp_path):
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from high_alt.map_prep.geo import OrthoRaster, open_map
    p = tmp_path / "m.tif"
    img = np.random.default_rng(0).integers(1, 4000, (512, 512), dtype=np.uint16)
    with rasterio.open(p, "w", driver="GTiff", width=512, height=512, count=1, dtype="uint16", crs="EPSG:32643",
                       transform=from_origin(300000.0, 2120000.0, 0.56, 0.56), nodata=0) as d:
        d.write(img, 1)
        d.build_overviews([2, 4], Resampling.average)
    with rasterio.open(p) as d:
        assert d.overviews(1) == [2, 4]                 # the file has them ...
    r = open_map(str(p))
    assert isinstance(r, OrthoRaster) and r.ds.overviews(1) == []   # ... the reader does not see them
    assert r.levels == []                               # no pre-shrunk copies either (only with cache=True, high_alt.map_prep.cache)

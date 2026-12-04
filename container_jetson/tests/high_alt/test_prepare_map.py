"""scripts/prepare_map.py base_copy: a 0.28 m map (organisers' final Cartosat-3 PAN) averaged to 0.56 m exactly like
scripts/prep/prep_cartosat.py did for the dev maps (plain 2x2 mean, truncated to uint16).

Ported to high_alt 7.0.0: scripts/prepare_map.py base_copy -> high_alt.map_prep.prepare.base_copy, which takes the output path (v7 chose <map dir>/ppt_derived/<stem>.base.tif itself and reused a newer copy; 7.0.0 always rebuilds).
"""
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from high_alt.map_prep.prepare import base_copy  # noqa: E402


def _write(path, img, res):
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", width=img.shape[1], height=img.shape[0], count=1, dtype="uint16",
                       crs="EPSG:32643", transform=from_origin(300000.0, 2120000.0, res, res), nodata=0) as d:
        d.write(img, 1)


def test_base_copy_averages_like_prep_cartosat(tmp_path):
    rng = np.random.default_rng(0)
    img = rng.integers(1, 2048, (1001, 1300), dtype=np.uint16)       # 11-bit values, odd height
    img[:40, :60] = 0                                                # no-data corner
    _write(tmp_path / "final.tif", img, 0.28)
    out = Path(base_copy(tmp_path / "final.tif", tmp_path / "ppt_derived" / "final.base.tif", 0.56,
                         strip=256))                             # several strips; 7.0.0: caller names the copy
    assert out.name == "final.base.tif" and out.parent.name == "ppt_derived"
    with rasterio.open(out) as d:
        got = d.read(1)
        assert abs(d.transform.a - 0.56) < 1e-9 and d.nodata == 0 and d.dtypes[0] == "uint16"
        assert d.overviews(1) == []                          # no overviews: shrunk on the fly
        assert (d.transform.c, d.transform.f) == (300000.0, 2120000.0)
    want = img[:1000].astype(np.float64).reshape(500, 2, 650, 2).mean(axis=(1, 3)).astype(np.uint16)
    assert got.shape == (500, 650) and np.array_equal(got, want)
    assert base_copy(tmp_path / "final.tif", out, 0.56) == str(out)  # v7: reused when newer than the map; 7.0.0: rebuilt


def test_base_copy_keeps_coarse_maps(tmp_path):
    _write(tmp_path / "m.tif", np.ones((64, 64), np.uint16), 0.56)
    assert base_copy(tmp_path / "m.tif", tmp_path / "ppt_derived" / "m.base.tif", 0.56) == str(tmp_path / "m.tif")

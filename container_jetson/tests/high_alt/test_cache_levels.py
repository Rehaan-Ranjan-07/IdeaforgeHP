"""high_alt 9.1.0: map cache x2..x16, and the serve defaults that go with it."""
import numpy as np
import pytest

from high_alt.map_prep import cache


def test_levels_and_versions():
    from high_alt import map_prep
    assert cache.LEVELS == (2, 4, 8, 10, 12, 14, 16) and cache.CACHE_VERSION == 2 and map_prep.FORMAT_VERSION == 3


def test_serve_defaults():
    from high_alt.runner import serve
    assert serve.SETTINGS["frame_time_limit_s"] == 30.0 and serve.SETTINGS["coarse_precomputed"] is False


def test_build_every_level_is_the_block_mean(tmp_path):
    """Strips of 1680 rows (lcm of the levels) keep every cell whole; each copy equals the block mean of the whole map."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    h, w = 3500, 1700                                  # more than two strips, not a multiple of any level
    a = (np.arange(h * w).reshape(h, w) % 251).astype(np.uint8)
    p = tmp_path / "m.tif"
    with rasterio.open(p, "w", driver="GTiff", width=w, height=h, count=1, dtype="uint8", crs="EPSG:32643",
                       transform=from_origin(500000, 3000000, 0.56, 0.56)) as ds:
        ds.write(a, 1)
    cache.build(p, log=lambda *_: None)
    for k in cache.LEVELS:
        with rasterio.open(tmp_path / "map_cache" / f"m.x{k}.tif") as ds:
            got = ds.read(1)
        assert got.shape == (h // k, w // k)
        want = np.rint(a[:h // k * k, :w // k * k].astype(np.float64).reshape(h // k, k, w // k, k).mean(axis=(1, 3)))
        assert np.array_equal(got, want.astype(np.uint8)), k
    assert [r for r, _ in cache.verify(p, log=lambda *_: None)][0] == pytest.approx(0.56 * 16)

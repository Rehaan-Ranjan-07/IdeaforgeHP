"""Ported to high_alt 7.0.0: imports only (ppt.maps.geo -> high_alt.map_prep.geo)."""
import numpy as np


def _write(path, bands, colorinterp=None):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", width=bands.shape[2], height=bands.shape[1], count=bands.shape[0],
                       dtype="uint16", crs="EPSG:32643", transform=from_origin(300000, 2120000, 0.3, 0.3)) as d:
        d.write(bands)
        if colorinterp:
            d.colorinterp = colorinterp


def _scene(rng, n=256):
    import cv2
    sm = lambda: cv2.normalize(cv2.GaussianBlur(rng.random((n, n)).astype(np.float32), (0, 0), 3), None, 0, 1,  # noqa: E731
                               cv2.NORM_MINMAX)
    vis, veg = sm(), sm()   # shared visible structure; vegetation (bright in NIR only)
    r, g, b = (1000 + 800 * vis + 50 * rng.random((n, n)) for _ in range(3))
    nir = 1500 + 300 * vis + 900 * veg
    return [x.astype(np.uint16) for x in (r, g, b, nir)]


def test_visible_bands_uses_colour_labels(tmp_path, capsys):
    import rasterio
    from rasterio.enums import ColorInterp as CI
    from high_alt.map_prep.geo import visible_bands
    r, g, b, nir = _scene(np.random.default_rng(0))
    p = tmp_path / "labelled.tif"            # NIR first, but the file says where red/green/blue are
    _write(p, np.stack([nir, nir, r, g, b, nir]), [CI.undefined, CI.undefined, CI.red, CI.green, CI.blue, CI.undefined])
    with rasterio.open(p) as ds:
        assert visible_bands(ds) == [3, 4, 5]
    assert "WARNING" not in capsys.readouterr().out


def test_visible_bands_warns_on_near_infrared(tmp_path, capsys):
    import rasterio
    from high_alt.map_prep.geo import visible_bands
    r, g, b, nir = _scene(np.random.default_rng(1))
    p = tmp_path / "nolabels.tif"            # no labels and NIR in band 1 -> default 1-3 must warn
    _write(p, np.stack([nir, g, b, r, nir, b]))
    with rasterio.open(p) as ds:
        ds_bands = visible_bands(ds)
    assert ds_bands == [1, 2, 3]
    assert "WARNING" in capsys.readouterr().out
